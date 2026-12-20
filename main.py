import argparse
from pathlib import Path
import pandas as pd
from src.sampling import split_dev_eval


def main() -> None:
    parser = argparse.ArgumentParser(description="Create stratified development and evaluation samples.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/combined_data.csv"),
        help="Input CSV file.",
    )
    parser.add_argument("--n-dev", type=int, default=4, help="Rows per stratum for development.")
    parser.add_argument("--n-eval", type=int, default=40, help="Rows per stratum for evaluation.")
    args = parser.parse_args()

    data = pd.read_csv(args.input)
    split_dev_eval(data, n_dev=args.n_dev, n_eval=args.n_eval)


if __name__ == "__main__":
    main()
