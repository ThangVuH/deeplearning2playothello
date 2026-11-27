"""Consolidate a directory of per-game .h5 files into a single .h5 dataset file.

data.py used to open one small HDF5 file per game (thousands of files for the
full dataset): the filesystem open/close overhead, repeated for every game on
every dataset build, was the main cost of loading the data. This script merges
all per-game files into a single file, keyed by game name exactly as before,
so data.py only needs to open one file per split.

Usage:
    python build_dataset.py <games_dir> <output_file.h5>

<games_dir>     directory containing the original one-file-per-game dataset
                (e.g. "664376.h5", each holding one dataset named "664376")
<output_file.h5>  path of the consolidated file to create; point
                dataset_conf["path_dataset"] at this file in the training scripts.
"""
import sys
import os
import h5py
from tqdm import tqdm


def build_dataset(games_dir, output_path):
    game_files = sorted(f for f in os.listdir(games_dir) if f.endswith(".h5"))
    if not game_files:
        raise FileNotFoundError(f"No .h5 files found in {games_dir}")

    with h5py.File(output_path, 'w') as out:
        for game_file in tqdm(game_files):
            game_name = game_file.replace(".h5", "")
            with h5py.File(os.path.join(games_dir, game_file), 'r') as src:
                out.create_dataset(game_name, data=src[game_name][:], compression="gzip")

    print(f"Wrote {len(game_files)} games to {output_path}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python build_dataset.py <games_dir> <output_file.h5>")
        sys.exit(1)
    build_dataset(sys.argv[1], sys.argv[2])
