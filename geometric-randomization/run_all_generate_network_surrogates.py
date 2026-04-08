import sys
import os
import glob
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor

betas = '1.2,1.3,1.4,1.5,1.6,1.7,1.8,1.9,2.0,2.1,2.2,2.3,2.4,2.5,2.6,2.7,2.8,2.9,3.0'
dims = '1,2,3,4,5,6,7'


def rewrite_edgelist(path, suffix='_fixed') -> str:
    new_edgelist_path = path + suffix
    with open(path, 'r') as f, open(new_edgelist_path, 'w') as f2:
        for line in f:
            if '#' in line:
                continue
            edge = [str(int(v[1:]) + 1) for v in line.split()]
            edge = ' '.join(edge)
            f2.write(edge + '\n')
    return new_edgelist_path


def process_folder(folder):
    edgelist = f'{folder}/net.edge'
    new_edgelist = rewrite_edgelist(edgelist)
    output_folder = f'{folder}/output'
    command = f'python3 generate_network_surrogates.py -i {new_edgelist} -o {output_folder} -b {betas} -d {dims} -n 10'
    os.system(command)


if __name__ == "__main__":
    input_folder = sys.argv[1]
    folders = glob.glob(f"{input_folder}/*/")
    
    with ThreadPoolExecutor(max_workers=48) as executor:
        list(tqdm(executor.map(process_folder, folders), total=len(folders)))
