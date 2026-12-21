import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.sampling import add_groups
from utility.scoring import CRITERIA


INPUT_PATH = ROOT / "data" / "output.csv"
OUTPUT_DIR = ROOT / "results" / "semantic_sensitivity"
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
D_GROUPS = ["G1", "G2", "G3", "G4", "G5"]
EXPECTED_ESSAYS = 150
N_BOOTSTRAP = 10_000
RANDOM_SEED = 52


def prepare_paired_data(
    data: pd.DataFrame, expected_essays: int = EXPECTED_ESSAYS
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Validate and return the same complete essays for every condition."""
    required = {"text_id", "condition"}
    required.update(f"predicted_{criterion}" for criterion in CRITERIA)
    required.update(f"human_{criterion}" for criterion in CRITERIA)
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Output data is missing columns: {sorted(missing)}")

    paired = data.copy()
    paired["text_id"] = paired["text_id"].astype(str)
    paired = paired[paired["condition"].isin(CONDITIONS)]
    paired = paired.drop_duplicates(["text_id", "condition"], keep="last")
    for criterion in CRITERIA:
        for prefix in ("predicted_", "human_"):
            column = f"{prefix}{criterion}"
            paired[column] = pd.to_numeric(paired[column], errors="coerce")

    condition_frames = {
        condition: paired[paired["condition"] == condition].set_index("text_id", drop=False)
        for condition in CONDITIONS
    }
    common_ids = set.intersection(*(set(frame.index) for frame in condition_frames.values()))
    score_columns = [f"{prefix}{c}" for prefix in ("predicted_", "human_") for c in CRITERIA]
    complete_ids = set(common_ids)
    for frame in condition_frames.values():
        complete_rows = frame[score_columns].notna().all(axis=1)
        complete_ids &= set(frame.index[complete_rows])

    ids = sorted(complete_ids)
    if len(ids) != expected_essays:
        raise ValueError(
            f"Expected {expected_essays} complete paired essays across all three conditions; "
            f"found {len(ids)}. Check output.csv for missing or invalid scores."
        )
    condition_frames = {condition: frame.reindex(ids) for condition, frame in condition_frames.items()}

    reference = condition_frames["full_rubric"][[f"human_{c}" for c in CRITERIA]].rename(
        columns={f"human_{c}": c for c in CRITERIA}
    )
    grouped = add_groups(reference.reset_index(drop=True))
    if (grouped["D_group"] == "Missing").any() or grouped["prof_group"].isna().any():
        raise ValueError("Some paired essays do not fit the project's D_group/proficiency strata.")
    grouped["stratum"] = grouped["D_group"].astype(str) + "|" + grouped["prof_group"].astype(str)
    grouped.index = ids
    return condition_frames, grouped


def stratified_bootstrap_indices(
    strata: pd.Series, n_bootstrap: int = N_BOOTSTRAP, seed: int = RANDOM_SEED
) -> np.ndarray:
    """Sample essays within strata, retaining each observed stratum size."""
    rng = np.random.default_rng(seed)
    stratum_positions = [
        np.flatnonzero(strata.to_numpy() == label)
        for label in pd.unique(strata)
    ]
    result = np.empty((n_bootstrap, len(strata)), dtype=int)
    for iteration in range(n_bootstrap):
        pieces = [
            rng.choice(positions, size=len(positions), replace=True)
            for positions in stratum_positions
        ]
        result[iteration] = np.concatenate(pieces)
    return result


def percentile_interval(values: np.ndarray) -> tuple[float, float, int]:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if not len(finite):
        return float("nan"), float("nan"), 0
    lower, upper = np.percentile(finite, [2.5, 97.5])
    return float(lower), float(upper), len(finite)


def correlation(x: np.ndarray, y: np.ndarray, method: str) -> tuple[float, str]:
    if len(x) < 2:
        return float("nan"), "insufficient_pairs"
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan"), "constant_input"
    if method == "spearman":
        x = rankdata(x, method="average")
        y = rankdata(y, method="average")
    elif method != "pearson":
        raise ValueError(f"Unsupported correlation method: {method}")
    value = float(np.corrcoef(x, y)[0, 1])
    return (value, "ok") if np.isfinite(value) else (float("nan"), "undefined")


def correlation_matrix(scores: np.ndarray, method: str) -> np.ndarray:
    matrix = np.full((scores.shape[1], scores.shape[1]), np.nan)
    active = [column for column in range(scores.shape[1]) if np.ptp(scores[:, column]) != 0]
    if not active:
        return matrix
    values = scores[:, active]
    if method == "spearman":
        values = rankdata(values, axis=0, method="average")
    elif method != "pearson":
        raise ValueError(f"Unsupported correlation method: {method}")
    active_matrix = np.atleast_2d(np.corrcoef(values, rowvar=False))
    matrix[np.ix_(active, active)] = active_matrix
    return matrix


def differentiation_summary(scores: np.ndarray) -> dict[str, float]:
    upper = np.triu_indices(scores.shape[1], k=1)
    pearson_matrix = correlation_matrix(scores, "pearson")
    spearman_matrix = correlation_matrix(scores, "spearman")
    pearson_values = pearson_matrix[upper]
    spearman_values = spearman_matrix[upper]
    pearson_values = pearson_values[np.isfinite(pearson_values)]
    spearman_values = spearman_values[np.isfinite(spearman_values)]
    return {
        "pearson_mean_off_diagonal": float(np.mean(pearson_values))
        if len(pearson_values)
        else float("nan"),
        "spearman_mean_off_diagonal": float(np.mean(spearman_values))
        if len(spearman_values)
        else float("nan"),
        "percent_identical_all_six": float(
            100 * np.mean(np.all(scores == scores[:, [0]], axis=1))
        ),
        "mean_within_essay_std": float(np.mean(np.std(scores, axis=1, ddof=1))),
    }


def batch_correlation_matrix(samples: np.ndarray, method: str) -> np.ndarray:
    """Correlation matrices for shape (bootstrap, essays, criteria)."""
    values = rankdata(samples, axis=1, method="average") if method == "spearman" else samples
    centered = values - values.mean(axis=1, keepdims=True)
    covariance = np.einsum("bni,bnj->bij", centered, centered)
    sums_sq = np.einsum("bni,bni->bi", centered, centered)
    denominator = np.sqrt(sums_sq[:, :, None] * sums_sq[:, None, :])
    with np.errstate(divide="ignore", invalid="ignore"):
        result = covariance / denominator
    return result


def batch_correlation(x: np.ndarray, y: np.ndarray, indices: np.ndarray, method: str) -> np.ndarray:
    x_samples = x[indices]
    y_samples = y[indices]
    if method == "spearman":
        x_samples = rankdata(x_samples, axis=1, method="average")
        y_samples = rankdata(y_samples, axis=1, method="average")
    x_centered = x_samples - x_samples.mean(axis=1, keepdims=True)
    y_centered = y_samples - y_samples.mean(axis=1, keepdims=True)
    numerator = np.sum(x_centered * y_centered, axis=1)
    denominator = np.sqrt(
        np.sum(x_centered**2, axis=1) * np.sum(y_centered**2, axis=1)
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        return numerator / denominator


def batch_differentiation_summary(scores: np.ndarray, indices: np.ndarray) -> dict[str, np.ndarray]:
    samples = scores[indices]
    upper = np.triu_indices(scores.shape[1], k=1)
    pearson = batch_correlation_matrix(samples, "pearson")[:, upper[0], upper[1]]
    spearman = batch_correlation_matrix(samples, "spearman")[:, upper[0], upper[1]]

    def finite_mean_by_row(values: np.ndarray) -> np.ndarray:
        finite = np.isfinite(values)
        totals = np.where(finite, values, 0.0).sum(axis=1)
        counts = finite.sum(axis=1)
        return np.divide(totals, counts, out=np.full(len(values), np.nan), where=counts > 0)

    return {
        "pearson_mean_off_diagonal": finite_mean_by_row(pearson),
        "spearman_mean_off_diagonal": finite_mean_by_row(spearman),
        "percent_identical_all_six": 100
        * np.all(samples == samples[:, :, [0]], axis=2).mean(axis=1),
        "mean_within_essay_std": np.std(samples, axis=2, ddof=1).mean(axis=1),
    }


def matrix_rows(
    scores: np.ndarray, rater: str, condition: str, criterion_names: list[str]
) -> list[dict]:
    result = []
    for method in ("pearson", "spearman"):
        for i, criterion_1 in enumerate(criterion_names):
            for j, criterion_2 in enumerate(criterion_names):
                value, status = correlation(scores[:, i], scores[:, j], method)
                result.append(
                    {
                        "rater": rater,
                        "condition": condition,
                        "method": method,
                        "criterion_1": criterion_1,
                        "criterion_2": criterion_2,
                        "correlation": value,
                        "n_essays": len(scores),
                        "status": status,
                    }
                )
    return result


def score_matrix(frame: pd.DataFrame, prefix: str, criteria: list[str]) -> np.ndarray:
    return frame[[f"{prefix}{criterion}" for criterion in criteria]].to_numpy(dtype=float)


def write_differentiation(
    frames: dict[str, pd.DataFrame], bootstrap_indices: np.ndarray
) -> None:
    summary_rows = []
    matrix_output = []
    sources = [(condition, "predicted") for condition in CONDITIONS]
    sources.append(("all_conditions", "human"))
    for condition, rater in sources:
        frame = frames["full_rubric"] if rater == "human" else frames[condition]
        prefix = "human_" if rater == "human" else "predicted_"
        scores = score_matrix(frame, prefix, ANALYTIC_CRITERIA)
        estimates = differentiation_summary(scores)
        bootstrap_estimates = batch_differentiation_summary(scores, bootstrap_indices)
        row = {"condition": condition, "rater": rater, "n_essays": len(frame), **estimates}
        for metric in estimates:
            lower, upper, n_valid = percentile_interval(bootstrap_estimates[metric])
            row[f"{metric}_ci_lower"] = lower
            row[f"{metric}_ci_upper"] = upper
            row[f"{metric}_bootstrap_valid"] = n_valid
        summary_rows.append(row)
        matrix_output.extend(matrix_rows(scores, rater, condition, ANALYTIC_CRITERIA))

    pd.DataFrame(summary_rows).to_csv(OUTPUT_DIR / "criterion_differentiation.csv", index=False)
    pd.DataFrame(matrix_output).to_csv(
        OUTPUT_DIR / "criterion_correlation_matrices.csv", index=False
    )


def write_prediction_sensitivity(
    frames: dict[str, pd.DataFrame],
    groups: pd.DataFrame,
    bootstrap_indices: np.ndarray,
) -> None:
    full = score_matrix(frames["full_rubric"], "predicted_", CRITERIA)
    shuffled = score_matrix(frames["shuffled_rubric"], "predicted_", CRITERIA)
    changes = shuffled - full
    sampled_changes = changes[bootstrap_indices]
    rows = []
    for criterion_index, criterion in enumerate(CRITERIA):
        absolute = np.abs(changes[:, criterion_index])
        signed = changes[:, criterion_index]
        lower, upper, n_valid = percentile_interval(
            np.mean(np.abs(sampled_changes[:, :, criterion_index]), axis=1)
        )
        signed_lower, signed_upper, _ = percentile_interval(
            np.mean(sampled_changes[:, :, criterion_index], axis=1)
        )
        unchanged_lower, unchanged_upper, _ = percentile_interval(
            100 * np.mean(sampled_changes[:, :, criterion_index] == 0, axis=1)
        )
        rows.append(
            {
                "criterion": criterion,
                "criterion_group": "manipulated"
                if criterion in MANIPULATED
                else "unchanged"
                if criterion in UNCHANGED
                else "overall",
                "n_essays": len(full),
                "mean_absolute_change": float(np.mean(absolute)),
                "mean_absolute_change_ci_lower": lower,
                "mean_absolute_change_ci_upper": upper,
                "mean_signed_change_shuffled_minus_full": float(np.mean(signed)),
                "mean_signed_change_ci_lower": signed_lower,
                "mean_signed_change_ci_upper": signed_upper,
                "percent_unchanged": float(100 * np.mean(signed == 0)),
                "percent_unchanged_ci_lower": unchanged_lower,
                "percent_unchanged_ci_upper": unchanged_upper,
                "bootstrap_valid": n_valid,
            }
        )

    manipulated_indices = [CRITERIA.index(criterion) for criterion in MANIPULATED]
    unchanged_indices = [CRITERIA.index(criterion) for criterion in UNCHANGED]
    per_essay_contrast = np.mean(np.abs(changes[:, manipulated_indices]), axis=1) - np.mean(
        np.abs(changes[:, unchanged_indices]), axis=1
    )
    sampled_abs = np.abs(sampled_changes)
    bootstrap_contrast = np.mean(sampled_abs[:, :, manipulated_indices], axis=2).mean(axis=1) - np.mean(
        sampled_abs[:, :, unchanged_indices], axis=2
    ).mean(axis=1)
    lower, upper, n_valid = percentile_interval(bootstrap_contrast)
    signed_group_contrast = np.mean(
        sampled_changes[:, :, manipulated_indices], axis=2
    ).mean(axis=1) - np.mean(sampled_changes[:, :, unchanged_indices], axis=2).mean(axis=1)
    signed_lower, signed_upper, _ = percentile_interval(signed_group_contrast)
    unchanged_group_contrast = 100 * (
        np.mean(sampled_changes[:, :, manipulated_indices] == 0, axis=2).mean(axis=1)
        - np.mean(sampled_changes[:, :, unchanged_indices] == 0, axis=2).mean(axis=1)
    )
    unchanged_lower, unchanged_upper, _ = percentile_interval(unchanged_group_contrast)
    rows.append(
        {
            "criterion": "manipulated_minus_unchanged",
            "criterion_group": "group_contrast",
            "n_essays": len(full),
            "mean_absolute_change": float(np.mean(per_essay_contrast)),
            "mean_absolute_change_ci_lower": lower,
            "mean_absolute_change_ci_upper": upper,
            "mean_signed_change_shuffled_minus_full": float(
                np.mean(np.mean(changes[:, manipulated_indices], axis=1))
                - np.mean(np.mean(changes[:, unchanged_indices], axis=1))
            ),
            "mean_signed_change_ci_lower": signed_lower,
            "mean_signed_change_ci_upper": signed_upper,
            "percent_unchanged": float(
                100
                * (
                    np.mean(changes[:, manipulated_indices] == 0)
                    - np.mean(changes[:, unchanged_indices] == 0)
                )
            ),
            "percent_unchanged_ci_lower": unchanged_lower,
            "percent_unchanged_ci_upper": unchanged_upper,
            "bootstrap_valid": n_valid,
        }
    )
    pd.DataFrame(rows).to_csv(OUTPUT_DIR / "prediction_sensitivity.csv", index=False)


def write_gap_analysis(
    frames: dict[str, pd.DataFrame],
    groups: pd.DataFrame,
    bootstrap_indices: np.ndarray,
) -> None:
    human_gap = (
        frames["full_rubric"]["human_Cohesion"].to_numpy(dtype=float)
        - frames["full_rubric"]["human_Grammar"].to_numpy(dtype=float)
    )
    rows = []
    group_values = groups["D_group"].astype(str).to_numpy()
    sampled_groups = group_values[bootstrap_indices]
    sampled_group_masks = {d_group: sampled_groups == d_group for d_group in D_GROUPS}
    for condition in CONDITIONS:
        frame = frames[condition]
        predicted_gap = (
            frame["predicted_Cohesion"].to_numpy(dtype=float)
            - frame["predicted_Grammar"].to_numpy(dtype=float)
        )
        gap_error = predicted_gap - human_gap
        for d_group in D_GROUPS:
            mask = group_values == d_group
            if not np.any(mask):
                rows.append(
                    {
                        "condition": condition,
                        "D_group": d_group,
                        "n_essays": 0,
                        "mean_human_gap": float("nan"),
                        "mean_predicted_gap": float("nan"),
                        "mean_gap_error": float("nan"),
                        "mean_absolute_gap_error": float("nan"),
                        "gap_error_ci_lower": float("nan"),
                        "gap_error_ci_upper": float("nan"),
                        "absolute_error_ci_lower": float("nan"),
                        "absolute_error_ci_upper": float("nan"),
                        "status": "empty_group",
                    }
                )
                continue

            sampled_error = gap_error[bootstrap_indices]
            sampled_mask = sampled_group_masks[d_group]
            denominator = sampled_mask.sum(axis=1)
            sampled_signed = (sampled_error * sampled_mask).sum(axis=1) / denominator
            sampled_absolute = (np.abs(sampled_error) * sampled_mask).sum(axis=1) / denominator
            lower_signed, upper_signed, _ = percentile_interval(sampled_signed)
            lower_abs, upper_abs, _ = percentile_interval(sampled_absolute)
            rows.append(
                {
                    "condition": condition,
                    "D_group": d_group,
                    "n_essays": int(mask.sum()),
                    "mean_human_gap": float(np.mean(human_gap[mask])),
                    "mean_predicted_gap": float(np.mean(predicted_gap[mask])),
                    "mean_gap_error": float(np.mean(gap_error[mask])),
                    "mean_absolute_gap_error": float(np.mean(np.abs(gap_error[mask]))),
                    "gap_error_ci_lower": lower_signed,
                    "gap_error_ci_upper": upper_signed,
                    "absolute_error_ci_lower": lower_abs,
                    "absolute_error_ci_upper": upper_abs,
                    "status": "ok",
                }
            )
    pd.DataFrame(rows).to_csv(OUTPUT_DIR / "gap_by_D_group.csv", index=False)


def classify_swap(identity_distance: float, swap_distance: float) -> str:
    if np.isclose(identity_distance, swap_distance):
        return "tied"
    return "identity" if identity_distance < swap_distance else "swapping"


def write_semantic_swapping(
    frames: dict[str, pd.DataFrame], bootstrap_indices: np.ndarray
) -> None:
    full = frames["full_rubric"]
    shuffled = frames["shuffled_rubric"]
    full_c = full["predicted_Cohesion"].to_numpy(dtype=float)
    full_g = full["predicted_Grammar"].to_numpy(dtype=float)
    shuffled_c = shuffled["predicted_Cohesion"].to_numpy(dtype=float)
    shuffled_g = shuffled["predicted_Grammar"].to_numpy(dtype=float)
    identity = np.abs(full_c - shuffled_c) + np.abs(full_g - shuffled_g)
    swap = np.abs(full_c - shuffled_g) + np.abs(full_g - shuffled_c)
    outcome = np.asarray([classify_swap(i, s) for i, s in zip(identity, swap)])
    populations = {
        "all_essays": np.ones(len(full), dtype=bool),
        "unequal_full_predictions": full_c != full_g,
    }
    rows = []
    for population, mask in populations.items():
        if not mask.any():
            for label in ("identity", "swapping", "tied"):
                rows.append(
                    {"population": population, "outcome": label, "n_essays": 0,
                     "percentage": float("nan"), "ci_lower": float("nan"),
                     "ci_upper": float("nan"), "mean_identity_distance": float("nan"),
                     "identity_distance_ci_lower": float("nan"),
                     "identity_distance_ci_upper": float("nan"),
                     "mean_swap_distance": float("nan"),
                     "swap_distance_ci_lower": float("nan"),
                     "swap_distance_ci_upper": float("nan"), "status": "empty_group"}
                )
            continue
        sampled_identity = identity[bootstrap_indices]
        sampled_swap = swap[bootstrap_indices]
        sampled_mask = mask[bootstrap_indices]
        sampled_count = sampled_mask.sum(axis=1)
        identity_lower, identity_upper, _ = percentile_interval(
            (sampled_identity * sampled_mask).sum(axis=1) / sampled_count
        )
        swap_lower, swap_upper, _ = percentile_interval(
            (sampled_swap * sampled_mask).sum(axis=1) / sampled_count
        )
        for label in ("identity", "swapping", "tied"):
            percentage = 100 * np.mean(outcome[mask] == label)
            sampled_mask = mask[bootstrap_indices]
            sampled_outcome = outcome[bootstrap_indices]
            denominator = sampled_mask.sum(axis=1)
            sampled_percentages = (
                100
                * ((sampled_outcome == label) & sampled_mask).sum(axis=1)
                / denominator
            )
            lower, upper, _ = percentile_interval(sampled_percentages)
            rows.append(
                {
                    "population": population,
                    "outcome": label,
                    "n_essays": int(mask.sum()),
                    "percentage": float(percentage),
                    "ci_lower": lower,
                    "ci_upper": upper,
                    "mean_identity_distance": float(np.mean(identity[mask])),
                    "identity_distance_ci_lower": identity_lower,
                    "identity_distance_ci_upper": identity_upper,
                    "mean_swap_distance": float(np.mean(swap[mask])),
                    "swap_distance_ci_lower": swap_lower,
                    "swap_distance_ci_upper": swap_upper,
                    "status": "ok",
                }
            )
    pd.DataFrame(rows).to_csv(OUTPUT_DIR / "semantic_swapping.csv", index=False)


def write_cross_criterion_alignment(
    frames: dict[str, pd.DataFrame], bootstrap_indices: np.ndarray
) -> None:
    rows = []
    for condition in CONDITIONS:
        frame = frames[condition]
        for predicted_criterion in MANIPULATED:
            predicted = frame[f"predicted_{predicted_criterion}"].to_numpy(dtype=float)
            for human_criterion in MANIPULATED:
                human = frame[f"human_{human_criterion}"].to_numpy(dtype=float)
                for method in ("pearson", "spearman"):
                    value, status = correlation(predicted, human, method)
                    bootstrap_values = batch_correlation(
                        predicted, human, bootstrap_indices, method
                    )
                    lower, upper, n_valid = percentile_interval(bootstrap_values)
                    rows.append(
                        {
                            "condition": condition,
                            "predicted_criterion": predicted_criterion,
                            "human_criterion": human_criterion,
                            "alignment": "corresponding"
                            if predicted_criterion == human_criterion
                            else "opposite",
                            "method": method,
                            "correlation": value,
                            "ci_lower": lower,
                            "ci_upper": upper,
                            "n_essays": len(frame),
                            "bootstrap_valid": n_valid,
                            "status": status,
                        }
                    )
    pd.DataFrame(rows).to_csv(OUTPUT_DIR / "cross_criterion_alignment.csv", index=False)


def write_aggregate_stability(
    frames: dict[str, pd.DataFrame], bootstrap_indices: np.ndarray
) -> None:
    full = frames["full_rubric"]
    shuffled = frames["shuffled_rubric"]
    full_analytic = score_matrix(full, "predicted_", ANALYTIC_CRITERIA).mean(axis=1)
    shuffled_analytic = score_matrix(shuffled, "predicted_", ANALYTIC_CRITERIA).mean(axis=1)
    full_pair = score_matrix(full, "predicted_", MANIPULATED).mean(axis=1)
    shuffled_pair = score_matrix(shuffled, "predicted_", MANIPULATED).mean(axis=1)
    full_overall = full["predicted_Overall"].to_numpy(dtype=float)
    shuffled_overall = shuffled["predicted_Overall"].to_numpy(dtype=float)
    aggregates = {
        "six_criterion_average": (full_analytic, shuffled_analytic),
        "cohesion_grammar_average": (full_pair, shuffled_pair),
        "overall_score": (full_overall, shuffled_overall),
    }
    rows = []
    for aggregate, (full_values, shuffled_values) in aggregates.items():
        signed = shuffled_values - full_values
        absolute = np.abs(signed)
        sampled_signed = signed[bootstrap_indices]
        lower_abs, upper_abs, n_valid_abs = percentile_interval(
            np.mean(np.abs(sampled_signed), axis=1)
        )
        lower_signed, upper_signed, n_valid_signed = percentile_interval(
            np.mean(sampled_signed, axis=1)
        )
        rows.append(
            {
                "aggregate": aggregate,
                "n_essays": len(full_values),
                "mean_absolute_change": float(np.mean(absolute)),
                "mean_absolute_change_ci_lower": lower_abs,
                "mean_absolute_change_ci_upper": upper_abs,
                "mean_signed_change_shuffled_minus_full": float(np.mean(signed)),
                "mean_signed_change_ci_lower": lower_signed,
                "mean_signed_change_ci_upper": upper_signed,
                "absolute_bootstrap_valid": n_valid_abs,
                "signed_bootstrap_valid": n_valid_signed,
            }
        )
    pd.DataFrame(rows).to_csv(OUTPUT_DIR / "aggregate_stability.csv", index=False)


def main() -> None:
    data = pd.read_csv(INPUT_PATH, dtype={"text_id": str})
    frames, groups = prepare_paired_data(data)
    bootstrap_indices = stratified_bootstrap_indices(groups["stratum"])
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    write_differentiation(frames, bootstrap_indices)
    write_prediction_sensitivity(frames, groups, bootstrap_indices)
    write_gap_analysis(frames, groups, bootstrap_indices)
    write_semantic_swapping(frames, bootstrap_indices)
    write_cross_criterion_alignment(frames, bootstrap_indices)
    write_aggregate_stability(frames, bootstrap_indices)


if __name__ == "__main__":
    main()
