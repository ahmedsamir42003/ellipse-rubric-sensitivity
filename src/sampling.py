from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd

D_LABELS = ["G1", "G2", "G3", "G4", "G5"]
PROF_LABELS = ["Low", "Medium", "High"]
STRATA_COLS = ["D_group", "prof_group"]


def add_groups(data: pd.DataFrame) -> pd.DataFrame:
    """Add D_group and prof_group columns (same logic as your notebook)."""
    df = data.copy()

    cohesion = pd.to_numeric(df["Cohesion"])
    grammar = pd.to_numeric(df["Grammar"])
    D = (cohesion - grammar).round(1)

    conditions = [D <= -1.0, D == -0.5, D == 0.0, D == 0.5, D >= 1.0]
    df["D_group"] = np.select(conditions, D_LABELS, default="Missing")

    df["prof_group"] = pd.cut(
        pd.to_numeric(df["Overall"]),
        bins=[0.0, 2.5, 3.5, 5.5],
        labels=PROF_LABELS,
        right=True,
        include_lowest=True,
    )
    return df


def split_dev_eval(
    data: pd.DataFrame,
    n_dev: int,
    n_eval: int,
    dev_dir: str = "data/development_data",
    eval_dir: str = "data/evaluation_data",
    random_state: int = 52,
) -> tuple[pd.DataFrame, pd.DataFrame]:

    if n_dev <= 0 or n_eval <= 0:
        raise ValueError("n_dev and n_eval must both be positive integers.")

    df = add_groups(data)
    df["orig_index"] = data.index  # keep a reference to the original rows

    # Drop essays that fall outside the defined groups
    valid = (df["D_group"] != "Missing") & df["prof_group"].notna()
    n_dropped = int((~valid).sum())
    if n_dropped:
        print(f"Dropped {n_dropped} essays with no D_group / prof_group.")
    df = df[valid].reset_index(drop=True)

    # Size of every stratum (empty strata count as 0)
    all_strata = pd.MultiIndex.from_tuples(
        list(product(D_LABELS, PROF_LABELS)), names=STRATA_COLS
    )
    sizes = (
        df.groupby(STRATA_COLS, observed=True).size()
        .reindex(all_strata, fill_value=0)
    )
    min_size = int(sizes.min())
    needed = n_dev + n_eval

    if needed > min_size:
        smallest = sizes.idxmin()
        raise ValueError(
            f"n_dev + n_eval = {needed} exceeds the smallest stratum "
            f"{smallest} which has {min_size} essays. "
            f"Choose n_dev + n_eval <= {min_size}."
        )

    dev_parts, eval_parts = [], []
    for _, g in df.groupby(STRATA_COLS, observed=True):
        shuffled = g.sample(frac=1, random_state=random_state)  # one shuffle per stratum
        dev_parts.append(shuffled.iloc[:n_dev])
        eval_parts.append(shuffled.iloc[n_dev:needed])  # disjoint slice

    dev = pd.concat(dev_parts).reset_index(drop=True)
    evl = pd.concat(eval_parts).reset_index(drop=True)

    # Safety check: no essay in both sets
    assert set(dev["orig_index"]).isdisjoint(evl["orig_index"]), "Overlap found!"

    # Save
    for out_dir, part, name in [(dev_dir, dev, "dev"), (eval_dir, evl, "eval")]:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        part.to_csv(Path(out_dir) / f"{name}.csv", index=False)

    print(f"Smallest stratum: {min_size} | dev: {len(dev)} rows | eval: {len(evl)} rows")
    return dev, evl
