import argparse

from utils.result_analysis import (
    compute_speedup, generate_plots, print_report,
)
from utils.utils import load_results_as_dataframe

if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog="Plot Benchmark Results")
    parser.add_argument(
        "--result-dir", type=str, default=".cache/result",
        help="directory containing benchmark result CSVs",
    )
    parser.add_argument(
        "--plot-dir", type=str, default=".cache/plots",
        help="directory to write plots into",
    )
    parser.add_argument(
        "--print-results", action="store_true", help="print results as table"
    )
    args = parser.parse_args()

    df = load_results_as_dataframe(args.result_dir)
    if df.empty:
        raise SystemExit(f"No benchmark results found in {args.result_dir}")

    paths = generate_plots(df, args.plot_dir)
    print(f"Wrote {len(paths)} plots to {args.plot_dir}")

    if args.print_results:
        print_report(compute_speedup(df))
