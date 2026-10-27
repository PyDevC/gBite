import argparse

from utils.bench_models import BenchmarkHfModel
from utils.bench_config import ResultConfig
from utils.utils import read_config, get_device, setup_run_directories

def run(config):
    timestamp_path = setup_run_directories()
    models = config["models"]
    backends = config["backends"]
    compile_strategy = config.get("compile_strategy", "one_shape")

    for model in models:
        for backend in backends:
            bench_hf = BenchmarkHfModel(
                model, backend, config["dynamic"], batch_sizes=config["batch_size"],
                num_warmup=3, num_iter=5,
            )

            result_config = ResultConfig(
                model, backend, config["dynamic"], get_device(), compile_strategy
            )
            bench_hf.benchmark(config["seqlen"], result_config, config["profile"], compile_strategy)
            df = result_config.save(timestamp_path, save=config["save_metrics"])
            if config["print"]:
                print(df)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog="Run Benchmarks")
    parser.add_argument("--config", required=True, type=str, help="yaml config path")

    args = parser.parse_args()
    config = read_config(args.config)
    run(config)
