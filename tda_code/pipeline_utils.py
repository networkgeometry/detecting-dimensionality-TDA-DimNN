from __future__ import annotations

import json
import math
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from tda_code.topological_functions import (
    clean_diagram_0,
    clean_diagram_1,
    compute_extended_persistence_diagram,
    total_persistence,
)
from tda_code.utils import solve_graph


REPO_ROOT = Path(__file__).resolve().parent.parent
ZENODO_DIR = REPO_ROOT / "zenodo"
DEFAULT_BUILD_DIR = REPO_ROOT / ".build"
CYCLES_SOURCE = REPO_ROOT / "cycles" / "compute_edgecycles.for"
DEFAULT_CLASSIFIER_PREFIX = (
    ZENODO_DIR
    / "models_and_outputs"
    / "adamw_columns_n_k_k2_kmin_kmax_knn_Ci_TPi"
)
DEFAULT_REGRESSION_PREFIX = (
    ZENODO_DIR
    / "models_and_outputs_regression"
    / "regression_columns_n_k_k2_kmin_kmax_knn_Ci_TPi"
)
DEFAULT_MLP_PREFIX = (
    ZENODO_DIR
    / "models_and_outputs_MLP"
    / "MLP_columns_n_k_k2_kmin_kmax_knn_Ci_TPi"
)
DEFAULT_TRAINING_DATA = ZENODO_DIR / "data_for_training_new_04_04_25.csv"
DEFAULT_REAL_NETWORK_FEATURES = ZENODO_DIR / "real_nets_properties__14_06_25.csv"
CYCLE_STATS_COLUMNS = [
    "triangles",
    "squares",
    "pentagons",
    "n_triangles",
    "n_squares",
    "n_pentagons",
]
FULL_FEATURE_COLUMNS = [
    "num_nodes",
    "avg_degree",
    "CV",
    "normalized_second_moment",
    "min_k",
    "max_k",
    "avg_knn",
    "Ct",
    "Cs",
    "Cp",
    "tp0_t",
    "tp0_s",
    "tp0_p",
    "tp1_t",
    "tp1_s",
    "tp1_p",
]


@dataclass(frozen=True)
class ModelBundle:
    model: object
    scaler: StandardScaler
    features: list[str]
    prefix: Path


def compile_cycles_binary(
    source_path: Path | str = CYCLES_SOURCE,
    build_dir: Path | str = DEFAULT_BUILD_DIR,
) -> Path:
    source_path = Path(source_path).resolve()
    build_dir = Path(build_dir).resolve()
    build_dir.mkdir(parents=True, exist_ok=True)
    binary_path = build_dir / f"{source_path.stem}_compiled"

    if binary_path.exists() and binary_path.stat().st_mtime >= source_path.stat().st_mtime:
        return binary_path

    subprocess.run(
        ["gfortran", "-O3", str(source_path), "-o", str(binary_path)],
        check=True,
    )
    return binary_path


def read_cycle_stats(stats_path: Path | str) -> pd.DataFrame:
    stats_path = Path(stats_path)
    with stats_path.open("r", encoding="utf-8") as handle:
        first_line = handle.readline().strip()
        second_line = handle.readline().strip()

    if not first_line:
        raise ValueError(f"Stats file is empty: {stats_path}")

    if any(character.isalpha() for character in first_line):
        headers = [value.strip() for value in first_line.split(";")]
        values = [float(value.strip()) for value in second_line.split(";")]
        return pd.DataFrame([dict(zip(headers, values))])

    separator = ";" if ";" in first_line else ","
    values = [float(value.strip()) for value in first_line.split(separator)]
    if len(values) != len(CYCLE_STATS_COLUMNS):
        raise ValueError(f"Unexpected stats format in {stats_path}")
    return pd.DataFrame([dict(zip(CYCLE_STATS_COLUMNS, values))])


def read_cycle_graphs(cycles_path: Path | str) -> tuple[nx.Graph, nx.Graph, nx.Graph]:
    df_cycles = pd.read_csv(cycles_path, header=None)
    df_cycles = df_cycles.drop([2, 4, 6], axis=1)
    df_cycles = df_cycles.rename(
        columns={0: "source", 1: "target", 3: "t", 5: "s", 7: "p"}
    )

    def graph_from_column(column: str) -> nx.Graph:
        graph = nx.Graph()
        graph.add_edges_from(
            (
                int(source),
                int(target),
                {"weight": float(weight)},
            )
            for source, target, weight in zip(
                df_cycles["source"], df_cycles["target"], df_cycles[column]
            )
        )
        return graph

    return (
        graph_from_column("t"),
        graph_from_column("s"),
        graph_from_column("p"),
    )


def run_cycles_binary(
    edge_path: Path | str,
    stats_path: Path | str,
    cycles_path: Path | str,
    cycles_binary: Path | str,
    degree_path: Path | str | None = None,
) -> None:
    edge_path = Path(edge_path).resolve()
    stats_path = Path(stats_path).resolve()
    cycles_path = Path(cycles_path).resolve()
    cycles_binary = Path(cycles_binary).resolve()
    degree_path = Path(degree_path).resolve() if degree_path else cycles_path.with_suffix(".deg")

    subprocess.run(
        [
            str(cycles_binary),
            str(edge_path),
            str(stats_path),
            str(degree_path),
            str(cycles_path),
        ],
        check=True,
    )


def compute_cycle_graphs_for_graph(
    graph: nx.Graph,
    cycles_binary: Path | str,
) -> tuple[nx.Graph, nx.Graph, nx.Graph, pd.DataFrame]:
    mapping = {node: index for index, node in enumerate(graph.nodes(), start=1)}
    relabeled_graph = nx.relabel_nodes(graph, mapping)

    with tempfile.TemporaryDirectory(prefix="edgecycles-") as temp_dir:
        temp_dir_path = Path(temp_dir)
        edge_path = temp_dir_path / "graph.edge"
        stats_path = temp_dir_path / "graph.stats"
        cycles_path = temp_dir_path / "graph.edge_cycles"
        degree_path = temp_dir_path / "graph.deg"
        nx.write_edgelist(relabeled_graph, edge_path, data=False)
        run_cycles_binary(
            edge_path=edge_path,
            stats_path=stats_path,
            cycles_path=cycles_path,
            degree_path=degree_path,
            cycles_binary=cycles_binary,
        )
        return (*read_cycle_graphs(cycles_path), read_cycle_stats(stats_path))


def _compute_structural_features(graph: nx.Graph) -> dict[str, float]:
    num_nodes = graph.number_of_nodes()
    degrees = np.asarray([degree for _, degree in graph.degree()], dtype=float)
    if num_nodes == 0 or degrees.size == 0:
        return {
            "num_nodes": float(num_nodes),
            "avg_degree": 0.0,
            "CV": 0.0,
            "normalized_second_moment": 0.0,
            "min_k": 0.0,
            "max_k": 0.0,
            "avg_knn": 0.0,
        }

    avg_degree = float(degrees.mean())
    variance = float(((degrees - avg_degree) ** 2).mean())
    std_dev = math.sqrt(variance)
    second_moment = float((degrees**2).mean())
    avg_knn_values = list(nx.average_neighbor_degree(graph).values())

    if avg_degree == 0.0:
        coefficient_variation = 0.0
        normalized_second_moment = 0.0
    else:
        coefficient_variation = std_dev / avg_degree
        normalized_second_moment = second_moment / (avg_degree**2)

    return {
        "num_nodes": float(num_nodes),
        "avg_degree": avg_degree,
        "CV": coefficient_variation,
        "normalized_second_moment": normalized_second_moment,
        "min_k": float(degrees.min()),
        "max_k": float(degrees.max()),
        "avg_knn": float(np.mean(avg_knn_values)) if avg_knn_values else 0.0,
    }


def _compute_persistence_features(graph: nx.Graph) -> tuple[float, float]:
    solved_graph = solve_graph(graph)
    diagram = compute_extended_persistence_diagram(solved_graph)
    return (
        total_persistence(clean_diagram_0(diagram)),
        total_persistence(clean_diagram_1(diagram)),
    )


def build_feature_row_from_cycle_graphs(
    graph_triangles: nx.Graph,
    graph_squares: nx.Graph,
    graph_pentagons: nx.Graph,
    stats_frame: pd.DataFrame,
) -> dict[str, float]:
    tp0_t, tp1_t = _compute_persistence_features(graph_triangles)
    tp0_s, tp1_s = _compute_persistence_features(graph_squares)
    tp0_p, tp1_p = _compute_persistence_features(graph_pentagons)

    feature_row = _compute_structural_features(graph_triangles)
    feature_row.update(
        {
            "Ct": float(stats_frame["triangles"].iloc[0]),
            "Cs": float(stats_frame["squares"].iloc[0]),
            "Cp": float(stats_frame["pentagons"].iloc[0]),
            "tp0_t": float(tp0_t),
            "tp0_s": float(tp0_s),
            "tp0_p": float(tp0_p),
            "tp1_t": float(tp1_t),
            "tp1_s": float(tp1_s),
            "tp1_p": float(tp1_p),
        }
    )
    return feature_row


def compute_feature_row_from_graph(
    graph: nx.Graph,
    cycles_binary: Path | str,
) -> dict[str, float]:
    graph_triangles, graph_squares, graph_pentagons, stats_frame = compute_cycle_graphs_for_graph(
        graph=graph,
        cycles_binary=cycles_binary,
    )
    return build_feature_row_from_cycle_graphs(
        graph_triangles=graph_triangles,
        graph_squares=graph_squares,
        graph_pentagons=graph_pentagons,
        stats_frame=stats_frame,
    )


def compute_feature_row_from_cycles_file(
    cycles_path: Path | str,
    stats_path: Path | str,
) -> dict[str, float]:
    graph_triangles, graph_squares, graph_pentagons = read_cycle_graphs(cycles_path)
    stats_frame = read_cycle_stats(stats_path)
    return build_feature_row_from_cycle_graphs(
        graph_triangles=graph_triangles,
        graph_squares=graph_squares,
        graph_pentagons=graph_pentagons,
        stats_frame=stats_frame,
    )


def load_model_bundle(model_prefix: Path | str) -> ModelBundle:
    from tensorflow import keras

    prefix = Path(model_prefix)
    if prefix.suffix == ".keras":
        prefix = prefix.with_suffix("")

    with prefix.with_suffix(".scaler.json").open("r", encoding="utf-8") as handle:
        scaler_data = json.load(handle)
    with prefix.with_suffix(".features.json").open("r", encoding="utf-8") as handle:
        feature_data = json.load(handle)

    scaler = StandardScaler()
    scaler.mean_ = np.asarray(scaler_data["mean"], dtype=float)
    scaler.scale_ = np.asarray(scaler_data["scale"], dtype=float)
    scaler.var_ = scaler.scale_ ** 2
    scaler.n_features_in_ = scaler.mean_.shape[0]

    model = keras.models.load_model(prefix.with_suffix(".keras"), compile=False)
    return ModelBundle(
        model=model,
        scaler=scaler,
        features=list(feature_data["features"]),
        prefix=prefix,
    )
