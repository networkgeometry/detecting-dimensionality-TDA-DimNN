import pandas as pd
import glob
from tqdm import tqdm

dfs = []

for file in tqdm(glob.glob("Results_tda/*.csv")):
    df = pd.read_csv(file)
    dfs.append(df)

final_df = pd.concat(dfs)
final_df.to_csv("data_for_training_new_04_04_25.csv", index=False)