import argparse
from pathlib import Path
import pandas as pd
from src.sampling import split_dev_eval
from src.run_exp import main as run_exp_main
from src.evaluation import main as evaluation_main
from src.semantic import main as semantic_main


def main() -> None:
    parser = argparse.ArgumentParser(description="Create stratified development and evaluation samples.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/combined_data.csv"),
        help="Input CSV file.",
    )
    parser.add_argument("--n-dev", type=int, default=4, help="Rows per stratum for development.")
    parser.add_argument("--n-eval", type=int, default=10, help="Rows per stratum for evaluation.")
    args = parser.parse_args()

    data = pd.read_csv(args.input)
    split_dev_eval(data, n_dev=args.n_dev, n_eval=args.n_eval)
    run_exp_main()
    evaluation_main()
    semantic_main()


if __name__ == "__main__":
    main()
