from pathlib import Path
import os
import time

import pandas as pd
import torch
import yaml

def setup_run_directories():
    bench_dir = os.path.dirname(os.path.dirname(__file__))
    timestamp = time.strftime("%Y-%m-%d_%H_%M")
    timestamp_path = Path(bench_dir, ".cache", timestamp)
    os.mkdir(timestamp_path)
    os.mkdir(timestamp_path / "result")
    os.mkdir(timestamp_path / "plots")
    os.mkdir(timestamp_path / "trace")
    return timestamp_path

def load_results_as_dataframe(result_path: Path | str) -> pd.DataFrame:
    results_dir = Path(result_path, "result") 
    csv_files = list(results_dir.glob("*/*/*.csv"))
    if not csv_files:
        return pd.DataFrame()

    frames = [pd.read_csv(f) for f in csv_files]
    df = pd.concat(frames)
    return df

def read_config(config_path: Path | str):
    with open(config_path) as file:
        config = yaml.safe_load(file)

    return config

def get_device():
    if torch.cuda.is_available():
        return "rocm" if torch.version.hip else "cuda"

    raise RuntimeError("Neither Cuda nor Rocm device found")
    
