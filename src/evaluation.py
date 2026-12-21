import sys
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.sampling import add_groups
from utility.scoring import CRITERIA, quadratic_weighted_kappa


INPUT_PATH = ROOT / "data" / "output.csv"
EVAL_PATH = ROOT / "data" / "evaluation_data" / "eval.csv"
METRICS_PATH = ROOT / "results" / "metrics.csv"
HYPOTHESIS_PATH = ROOT / "results" / "hypothesis_analysis.csv"
CONDITIONS = ["full_rubric", "names_only", "shuffled_rubric"]
ANALYTIC_CRITERIA = [
    "Cohesion",
    "Syntax",
    "Vocabulary",
    "Phraseology",
    "Grammar",
    "Conventions",
]
MANIPULATED = ["Cohesion", "Grammar"]
UNCHANGED = ["Syntax", "Vocabulary", "Phraseology", "Conventions"]
N_BOOTSTRAP = 10_000
RANDOM_SEED = 52
ALPHA = 0.05
HYPOTHESIS_COLUMNS = [
    "hypothesis",
    "comparison",
    "criterion_group",
    "metric",
    "estimate",
    "ci_lower",
    "ci_upper",
    "p_value",
    "p_value_adjusted",
    "alternative",
    "correction_family",
    "n_essays",
    "n_bootstrap",
    "significant",
]


def calculate_metrics(data: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for condition, condition_data in data.groupby("condition", sort=True):
        for criterion in CRITERIA:
            predicted_col = f"predicted_{criterion}"
            human_col = f"human_{criterion}"
            paired = condition_data[[predicted_col, human_col]].apply(
                pd.to_numeric, errors="coerce"
            ).dropna()
            predicted = paired[predicted_col].astype(float).to_numpy()
            human = paired[human_col].astype(float).to_numpy()

            predicted_std = float(np.std(predicted, ddof=1)) if len(paired) > 1 else float("nan")
            human_std = float(np.std(human, ddof=1)) if len(paired) > 1 else float("nan")
            sd_ratio = (
                predicted_std / human_std
                if np.isfinite(human_std) and human_std != 0
                else float("nan")
            )
            rows.append(
                {
                    "condition": condition,
                    "criterion": criterion,
                    "n": len(paired),
                    "qwk": quadratic_weighted_kappa(human.tolist(), predicted.tolist()),
                    "mae": float(np.mean(np.abs(predicted - human)))
                    if len(paired)
                    else float("nan"),
                    "mean_signed_error": float(np.mean(predicted - human))
                    if len(paired)
                    else float("nan"),
                    "predicted_std": predicted_std,
                    "human_std": human_std,
                    "sd_ratio": sd_ratio,
                }
            )
    return pd.DataFrame(rows)


def holm_adjust(p_values: list[float]) -> list[float]:
    """Return Holm step-down adjusted p-values in their original order."""
    values = np.asarray(p_values, dtype=float)
    adjusted = np.full(values.shape, np.nan)
    finite_indices = np.flatnonzero(np.isfinite(values))
    if not len(finite_indices):
        return adjusted.tolist()
    order = finite_indices[np.argsort(values[finite_indices])]
    running_max = 0.0
    total = len(order)
    for rank, index in enumerate(order):
        running_max = max(running_max, (total - rank) * values[index])
        adjusted[index] = min(1.0, running_max)
    return adjusted.tolist()


def make_test_row(
    *,
    hypothesis: str,
    comparison: str,
    criterion_group: str,
    estimate: float,
    bootstrap_values: np.ndarray,
    alternative: str,
    correction_family: str,
    n_essays: int,
) -> dict:
    finite = bootstrap_values[np.isfinite(bootstrap_values)]
    if not len(finite) or not np.isfinite(estimate):
        lower = upper = p_value = float("nan")
    else:
        lower, upper = np.percentile(finite, [2.5, 97.5]).tolist()
        centered = finite - estimate
        if alternative == "two-sided":
            extreme = np.count_nonzero(np.abs(centered) >= abs(estimate))
        elif alternative == "greater":
            extreme = np.count_nonzero(centered >= estimate)
        else:
            raise ValueError(f"Unsupported alternative: {alternative}")
        p_value = (extreme + 1) / (len(finite) + 1)
    return {
        "hypothesis": hypothesis,
        "comparison": comparison,
        "criterion_group": criterion_group,
        "metric": "QWK",
        "estimate": estimate,
        "ci_lower": lower,
        "ci_upper": upper,
        "p_value": p_value,
        "p_value_adjusted": float("nan"),
        "alternative": alternative,
        "correction_family": correction_family,
        "n_essays": n_essays,
        "n_bootstrap": N_BOOTSTRAP,
        "significant": False,
    }


def add_diagnostic(rows: list[dict], comparison: str, group: str, metric: str, value: float, n: int) -> None:
    rows.append(
        {
            "hypothesis": "diagnostic",
            "comparison": comparison,
            "criterion_group": group,
            "metric": metric,
            "estimate": value,
            "ci_lower": float("nan"),
            "ci_upper": float("nan"),
            "p_value": float("nan"),
            "p_value_adjusted": float("nan"),
            "alternative": "",
            "correction_family": "",
            "n_essays": n,
            "n_bootstrap": 0,
            "significant": "",
        }
    )


def main() -> None:
    data = pd.read_csv(INPUT_PATH, dtype={"text_id": str})
    required = {"text_id", "condition"}
    required.update(f"predicted_{criterion}" for criterion in CRITERIA)
    required.update(f"human_{criterion}" for criterion in CRITERIA)
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"{INPUT_PATH.name} is missing columns: {sorted(missing)}")

    # If prompt versions created duplicate rows, use the most recently appended result.
    data = data.drop_duplicates(["text_id", "condition"], keep="last").copy()
    data = data[data["condition"].isin(CONDITIONS)].copy()
    for criterion in CRITERIA:
        for prefix in ("predicted_", "human_"):
            column = f"{prefix}{criterion}"
            data[column] = pd.to_numeric(data[column], errors="coerce")

    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    calculate_metrics(data).to_csv(METRICS_PATH, index=False)

    eval_data = pd.read_csv(EVAL_PATH, dtype={"text_id_kaggle": str})
    expected_ids = set(eval_data["text_id_kaggle"].dropna().astype(str))
    by_condition = {
        condition: data[data["condition"] == condition].set_index("text_id", drop=False)
        for condition in CONDITIONS
    }
    full_complete = set(expected_ids)
    for condition in CONDITIONS:
        table = by_condition[condition]
        complete_mask = table[
            [f"predicted_{c}" for c in CRITERIA] + [f"human_{c}" for c in CRITERIA]
        ].notna().all(axis=1)
        full_complete &= set(table.index[complete_mask].astype(str))

    reference = by_condition["full_rubric"].reindex(sorted(full_complete))
    reference_scores = reference[
        [f"human_{c}" for c in CRITERIA]
    ].rename(columns={f"human_{c}": c for c in CRITERIA})
    groups = add_groups(reference_scores.reset_index(drop=True))
    valid_strata = (groups["D_group"] != "Missing") & groups["prof_group"].notna()
    valid_ids = set(reference.index[valid_strata].astype(str))
    analysis_ids = sorted(valid_ids)
    excluded_from_primary = len(expected_ids - valid_ids)

    hypothesis_rows: list[dict] = []
    for condition in CONDITIONS:
        table = by_condition[condition]
        complete_mask = table[
            [f"predicted_{c}" for c in CRITERIA] + [f"human_{c}" for c in CRITERIA]
        ].notna().all(axis=1)
        condition_complete_ids = set(table.index[complete_mask].astype(str))
        add_diagnostic(
            hypothesis_rows,
            "condition_coverage",
            condition,
            "missing_or_incomplete_essays",
            len(expected_ids - condition_complete_ids),
            len(analysis_ids),
        )
    add_diagnostic(
        hypothesis_rows,
        "primary_sample_exclusions",
        "all_conditions",
        "excluded_essays",
        excluded_from_primary,
        len(analysis_ids),
    )

    grouped_indices: dict[str, np.ndarray] = {}
    for position, stratum in enumerate(
        groups.loc[valid_strata, "D_group"].astype(str)
        + "|"
        + groups.loc[valid_strata, "prof_group"].astype(str)
    ):
        grouped_indices.setdefault(stratum, []).append(position)
    grouped_indices = {key: np.asarray(value, dtype=int) for key, value in grouped_indices.items()}
    for stratum, positions in sorted(grouped_indices.items()):
        add_diagnostic(
            hypothesis_rows,
            "achieved_sampling_distribution",
            stratum,
            "n_essays",
            len(positions),
            len(analysis_ids),
        )

    if not analysis_ids:
        raise ValueError("No complete essays with valid bootstrap strata were found.")

    prediction: dict[str, dict[str, np.ndarray]] = {}
    human: dict[str, dict[str, np.ndarray]] = {}
    for condition in CONDITIONS:
        condition_rows = by_condition[condition].reindex(analysis_ids)
        prediction[condition] = {
            criterion: condition_rows[f"predicted_{criterion}"].to_numpy(dtype=float)
            for criterion in CRITERIA
        }
        human[condition] = {
            criterion: condition_rows[f"human_{criterion}"].to_numpy(dtype=float)
            for criterion in CRITERIA
        }

    def qwk_for(indices: np.ndarray, condition: str, criterion: str) -> float:
        return quadratic_weighted_kappa(
            human[condition][criterion][indices].tolist(),
            prediction[condition][criterion][indices].tolist(),
        )

    def qwk_vector(indices: np.ndarray) -> dict[tuple[str, str], float]:
        return {
            (condition, criterion): qwk_for(indices, condition, criterion)
            for condition in CONDITIONS
            for criterion in CRITERIA
        }

    all_indices = np.arange(len(analysis_ids), dtype=int)
    observed = qwk_vector(all_indices)
    rng = np.random.default_rng(RANDOM_SEED)
    bootstrap_qwks: list[dict[tuple[str, str], float]] = []
    for _ in range(N_BOOTSTRAP):
        sampled = np.concatenate(
            [rng.choice(positions, size=len(positions), replace=True) for positions in grouped_indices.values()]
        )
        bootstrap_qwks.append(qwk_vector(sampled))

    bootstrap_contrasts: dict[str, np.ndarray] = {}
    def register(
        key: str,
        hypothesis: str,
        comparison: str,
        criterion_group: str,
        estimate: float,
        values: list[float],
        alternative: str,
        family: str,
    ) -> None:
        bootstrap_contrasts[key] = np.asarray(values, dtype=float)
        row = make_test_row(
            hypothesis=hypothesis,
            comparison=comparison,
            criterion_group=criterion_group,
            estimate=estimate,
            bootstrap_values=bootstrap_contrasts[key],
            alternative=alternative,
            correction_family=family,
            n_essays=len(analysis_ids),
        )
        hypothesis_rows.append(row)

    # H1: macro-average QWK over the six analytic criteria, excluding Overall.
    h1_values = [
        observed[("full_rubric", c)] - observed[("names_only", c)]
        for c in ANALYTIC_CRITERIA
    ]
    register(
        "H1_macro",
        "H1",
        "full_rubric_minus_names_only",
        "macro_average",
        float(np.mean(h1_values)),
        [
            float(
                np.mean(
                    [
                        sample[("full_rubric", c)] - sample[("names_only", c)]
                        for c in ANALYTIC_CRITERIA
                    ]
                )
            )
            for sample in bootstrap_qwks
        ],
        "two-sided",
        "primary_hypotheses",
    )

    # H2: mean Full-minus-Shuffled QWK difference for Cohesion and Grammar.
    h2_observed = [
        observed[("full_rubric", c)] - observed[("shuffled_rubric", c)] for c in MANIPULATED
    ]
    register(
        "H2_manipulated_mean",
        "H2",
        "full_rubric_minus_shuffled_rubric",
        "Cohesion_and_Grammar",
        float(np.mean(h2_observed)),
        [
            float(
                np.mean(
                    [sample[("full_rubric", c)] - sample[("shuffled_rubric", c)] for c in MANIPULATED]
                )
            )
            for sample in bootstrap_qwks
        ],
        "greater",
        "primary_hypotheses",
    )

    # H3: manipulated minus unchanged mean Full-minus-Shuffled QWK degradation.
    h3_observed = float(
        np.mean([observed[("full_rubric", c)] - observed[("shuffled_rubric", c)] for c in MANIPULATED])
        - np.mean([observed[("full_rubric", c)] - observed[("shuffled_rubric", c)] for c in UNCHANGED])
    )
    register(
        "H3_localization",
        "H3",
        "manipulated_minus_unchanged_degradation",
        "Cohesion_and_Grammar_vs_four_unchanged",
        h3_observed,
        [
            float(
                np.mean(
                    [sample[("full_rubric", c)] - sample[("shuffled_rubric", c)] for c in MANIPULATED]
                )
                - np.mean(
                    [sample[("full_rubric", c)] - sample[("shuffled_rubric", c)] for c in UNCHANGED]
                )
            )
            for sample in bootstrap_qwks
        ],
        "greater",
        "primary_hypotheses",
    )

    # Secondary two-sided criterion-level contrasts, corrected within comparison family.
    for criterion in CRITERIA:
        register(
            f"H1_{criterion}",
            "H1_secondary",
            "full_rubric_minus_names_only",
            criterion,
            observed[("full_rubric", criterion)] - observed[("names_only", criterion)],
            [sample[("full_rubric", criterion)] - sample[("names_only", criterion)] for sample in bootstrap_qwks],
            "two-sided",
            "full_vs_names_by_criterion",
        )
        register(
            f"secondary_shuffle_{criterion}",
            "secondary",
            "full_rubric_minus_shuffled_rubric",
            criterion,
            observed[("full_rubric", criterion)] - observed[("shuffled_rubric", criterion)],
            [sample[("full_rubric", criterion)] - sample[("shuffled_rubric", criterion)] for sample in bootstrap_qwks],
            "two-sided",
            "full_vs_shuffled_by_criterion",
        )

    # Exploratory Shuffled-versus-Names Only comparisons.
    for criterion in CRITERIA:
        register(
            f"exploratory_{criterion}",
            "exploratory",
            "shuffled_rubric_minus_names_only",
            criterion,
            observed[("shuffled_rubric", criterion)] - observed[("names_only", criterion)],
            [sample[("shuffled_rubric", criterion)] - sample[("names_only", criterion)] for sample in bootstrap_qwks],
            "two-sided",
            "shuffled_vs_names_by_criterion",
        )

    family_indices: dict[str, list[int]] = {}
    for row_index, row in enumerate(hypothesis_rows):
        family = row["correction_family"]
        if family:
            family_indices.setdefault(family, []).append(row_index)
    for family, indices in family_indices.items():
        adjusted = holm_adjust([hypothesis_rows[i]["p_value"] for i in indices])
        for row_index, adjusted_p in zip(indices, adjusted):
            hypothesis_rows[row_index]["p_value_adjusted"] = adjusted_p
            hypothesis_rows[row_index]["significant"] = bool(
                np.isfinite(adjusted_p) and adjusted_p < ALPHA
            )

    HYPOTHESIS_PATH.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(hypothesis_rows, columns=HYPOTHESIS_COLUMNS).to_csv(HYPOTHESIS_PATH, index=False)


if __name__ == "__main__":
    main()
