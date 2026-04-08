from __future__ import annotations

import random

import numpy as np
import tensorflow as tf

from tda_code.pipeline_utils import (
    DEFAULT_CLASSIFIER_PREFIX,
    DEFAULT_MLP_PREFIX,
    DEFAULT_REAL_NETWORK_FEATURES,
    DEFAULT_REGRESSION_PREFIX,
    DEFAULT_TRAINING_DATA,
)


FEATURE_SETS = [
    [
        "num_nodes",
        "avg_degree",
        "normalized_second_moment",
        "min_k",
        "max_k",
        "avg_knn",
        "Ct",
        "Cs",
        "Cp",
        "tp1_t",
        "tp1_s",
        "tp1_p",
    ],
    [
        "num_nodes",
        "avg_degree",
        "normalized_second_moment",
        "min_k",
        "max_k",
        "Ct",
        "Cs",
        "Cp",
        "tp1_t",
        "tp1_s",
        "tp1_p",
    ],
    [
        "num_nodes",
        "avg_degree",
        "normalized_second_moment",
        "Ct",
        "Cs",
        "Cp",
        "tp1_t",
        "tp1_s",
        "tp1_p",
    ],
    ["num_nodes", "avg_degree", "Ct", "Cs", "Cp", "tp1_t", "tp1_s", "tp1_p"],
    ["num_nodes", "Ct", "Cs", "Cp", "tp1_t", "tp1_s", "tp1_p"],
    ["Ct", "Cs", "Cp", "tp1_t", "tp1_s", "tp1_p"],
    ["tp1_t", "tp1_s", "tp1_p"],
    ["num_nodes", "tp1_t", "tp1_s", "tp1_p"],
    ["num_nodes", "avg_degree", "tp1_t", "tp1_s", "tp1_p"],
    ["num_nodes", "avg_degree", "normalized_second_moment", "tp1_t", "tp1_s", "tp1_p"],
    [
        "num_nodes",
        "avg_degree",
        "normalized_second_moment",
        "min_k",
        "max_k",
        "tp1_t",
        "tp1_s",
        "tp1_p",
    ],
    [
        "num_nodes",
        "avg_degree",
        "normalized_second_moment",
        "min_k",
        "max_k",
        "avg_knn",
        "tp1_t",
        "tp1_s",
        "tp1_p",
    ],
    ["Ct", "Cs", "Cp"],
    ["num_nodes", "Ct", "Cs", "Cp"],
    ["num_nodes", "avg_degree", "Ct", "Cs", "Cp"],
    ["num_nodes", "avg_degree", "normalized_second_moment", "Ct", "Cs", "Cp"],
    [
        "num_nodes",
        "avg_degree",
        "normalized_second_moment",
        "min_k",
        "max_k",
        "Ct",
        "Cs",
        "Cp",
    ],
    [
        "num_nodes",
        "avg_degree",
        "normalized_second_moment",
        "min_k",
        "max_k",
        "avg_knn",
        "Ct",
        "Cs",
        "Cp",
    ],
]

SET_NAMES = [
    "n_k_k2_kmin_kmax_knn_Ci_TPi",
    "n_k_k2_kmin_kmax_Ci_TPi",
    "n_k_k2_Ci_TPi",
    "n_k_Ci_TPi",
    "n_Ci_TPi",
    "Ci_TPi",
    "TPi",
    "n_TPi",
    "n_k_TPi",
    "n_k_k2_TPi",
    "n_k_k2_kmin_kmax_TPi",
    "n_k_k2_kmin_kmax_knn_TPi",
    "Ci",
    "n_Ci",
    "n_k_Ci",
    "n_k_k2_Ci",
    "n_k_k2_kmin_kmax_Ci",
    "n_k_k2_kmin_kmax_knn_Ci",
]

HIDDEN_LAYER_SIZES = [
    32,
    64,
    64,
    128,
    256,
    512,
    1024,
    1024,
    512,
    256,
    128,
    64,
    64,
    64,
    32,
    32,
    16,
    16,
    16,
    8,
    8,
]


def configure_gpu(gpu_index: int | None) -> None:
    if gpu_index is None:
        return

    gpus = tf.config.list_physical_devices("GPU")
    if not gpus:
        return
    if gpu_index < 0 or gpu_index >= len(gpus):
        raise ValueError(f"GPU index {gpu_index} is out of range for {len(gpus)} devices")

    try:
        selected_gpu = gpus[gpu_index]
        tf.config.set_visible_devices([selected_gpu], "GPU")
        tf.config.experimental.set_memory_growth(selected_gpu, True)
    except RuntimeError as exc:
        raise RuntimeError("GPU visibility must be configured before TensorFlow initialization") from exc


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)
