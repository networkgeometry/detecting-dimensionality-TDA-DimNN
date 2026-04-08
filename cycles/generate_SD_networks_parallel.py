import os
import sys
from yaml import safe_load
import itertools
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed


def run_command(params, output_folder, i):
    n, g, k, b, d = params
    command = f'./genSD -b {d*b} -d {d} -n {n} -k {k} -g {g} -o {output_folder}/net_N{n}_k{k}_gamma{g}_beta{b}_dim{d}_i{i}'
    os.system(command)
    return (n, g, k, b, d)

if __name__ == '__main__':
    config = safe_load(open(sys.argv[1], "r"))
    output_folder = sys.argv[2]
    os.makedirs(output_folder, exist_ok=True)

    os.system('g++ -O3 -std=c++17 -lboost_system -lboost_math_c99 SD-model/src/generatingSD_unix.cpp -o genSD')

    params = list(itertools.product(*[config['size'], config['gamma'], config['kmean'], config['beta'], config['dimension']]))
    progress_bar = tqdm(total=len(params) * config['ntimes'])

    with ProcessPoolExecutor(max_workers=32) as executor:
        futures = []
        for i in range(config['ntimes']):
            for param_set in params:
                futures.append(executor.submit(run_command, param_set, output_folder, i+50))

        for future in as_completed(futures):
            result = future.result()
            n, g, k, b, d = result
            progress_bar.update()
            progress_bar.set_postfix({'n': n, 'gamma': g, 'kmean': k, 'beta': b, 'dimension': d})

    progress_bar.close()
