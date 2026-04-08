import sys
import os
from pathlib import Path

# betas = '1.2,1.3,1.4,1.5,1.6,1.7,1.8,1.9,2.0,2.1,2.2,2.3,2.4,2.5,2.6,2.7,2.8,2.9,3.0,3.2,3.4,3.6'
# dims = '1,2,3,4,5,6,7,8'

betas = '1.5'
dims = '1,2,3,4,5'
num_processes = 32

if __name__ == "__main__":
    input_edgelist = sys.argv[1]
    p = Path(input_edgelist)
    output_folder = f'{p.parent}/output_email_eu'
    command = f'python3 generate_network_surrogates_parallel.py -i {input_edgelist} -o {output_folder} -b {betas} -d {dims} -n 10 -p {num_processes}'
    os.system(command)
