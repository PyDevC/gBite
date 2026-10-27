import argparse
import yaml

if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog="Run Benchmarks")
    parser.add_argument("--config-save", required=True, type=str, help="file name to save as.")
    parser.add_argument("--models", type=str, default="", help="comma separated model names")
    parser.add_argument(
        "--backends", type=str, default="eager", help="comma separated backends to compile on. Default: eager"
    )
    parser.add_argument("--dynamic", action="store_true", help="compile on dynamic shapes")
    parser.add_argument(
        "--compile-strategy", type=str, default="one_shape",
        choices=["one_shape", "n_shapes"], help="compilation strategy to benchmark"
    )
    parser.add_argument("--profile", action="store_true", help="profile everything")
    parser.add_argument("--print", action="store_true", help="print results as table")
    parser.add_argument("--save-metrics", action="store_true", help="save metrics")
    parser.add_argument("--seqlen", type=str, default="", help="run on seqlen range")
    parser.add_argument("--batch-size", type=str, default="", help="run batch size range")

    args = parser.parse_args()

    config = dict()
    config["models"] = args.models.split(",") if args.models else []
    config["backends"] = args.backends.split(",")
    config["dynamic"] = args.dynamic
    config["compile_strategy"] = args.compile_strategy
    config["profile"] = args.profile
    config["print"] = args.print
    config["save_metrics"] = args.save_metrics

    _args_bs = args.seqlen
    if not _args_bs:
        config["seqlen"] = [128]
    else:
        config["seqlen"] = [int(seqlen) for seqlen in _args_bs.split(",")]

    _args_bs = args.batch_size
    if not _args_bs:
        config["batch_size"] = [128]
    else:
        config["batch_size"] = [int(bs) for bs in _args_bs.split(",")]

    with open(args.config_save, "w") as file:
        yaml.dump(config, file)

    print(f"written new yaml config file at: {args.config_save}")

