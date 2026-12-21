import hashlib
import json
import os
import sys
from pathlib import Path

import mlflow
import pandas as pd
from dotenv import load_dotenv


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utility.scoring import (
    CRITERIA,
    build_prompt,
    load_cache,
    make_conditions,
    quadratic_weighted_kappa,
    request_with_retry,
)


DATA_PATH = ROOT / "data" / "development_data" / "dev.csv"
PROMPT_PATH = ROOT / "prompts" / "prompt.txt"
RUBRIC_PATH = ROOT / "prompts" / "ell_rubrics.json"
TERMS_PATH = ROOT / "prompts" / "key_terms.txt"
SCORE_COLUMNS = {criterion: criterion for criterion in CRITERIA}


def main() -> None:
    load_dotenv(ROOT / ".env")
    model_url = os.environ["MODEL_URL"]
    api_key = os.environ.get("MODEL_API_KEY", "")
    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
    experiment = os.environ.get("MLFLOW_EXPERIMENT", "rubric_development")
    if mlflow.get_experiment_by_name(experiment) is None:
        artifacts = (ROOT / f"mlruns_{experiment}").as_uri()
        mlflow.create_experiment(experiment, artifact_location=artifacts)
    mlflow.set_experiment(experiment)

    data = pd.read_csv(DATA_PATH)
    template = PROMPT_PATH.read_text(encoding="utf-8")
    rubrics = json.loads(RUBRIC_PATH.read_text(encoding="utf-8"))
    terms = TERMS_PATH.read_text(encoding="utf-8").strip()
    conditions = make_conditions(rubrics, terms)
    results: dict[str, dict[str, list[float]]] = {
        condition: {criterion: [] for criterion in CRITERIA} for condition in conditions
    }

    cache_path = ROOT / f"scores_{experiment}.jsonl"
    cache = load_cache(cache_path)

    for _, row in data.iterrows():
        essay_id = str(row["text_id_kaggle"])
        essay = str(row["full_text"])
        for condition, parts in conditions.items():
            prompt = build_prompt(template, parts["rubric"], parts["terms"], essay)
            digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:12]
            key = f"{essay_id}|{condition}|{digest}"

            if key in cache:  # already scored in an earlier run
                for criterion in CRITERIA:
                    results[condition][criterion].append(cache[key][criterion])
                continue

            print(f"{essay_id} [{condition}]: sending {len(prompt)} characters", flush=True)
            scores, raw_output = request_with_retry(prompt, essay_id, model_url, api_key)
            with mlflow.start_run(run_name=f"{essay_id}-{condition}"):
                mlflow.set_tags({"essay_id": essay_id, "condition": condition})
                mlflow.log_text(prompt, "prompt.txt")
                mlflow.log_text(raw_output, "model_output.txt")
                for criterion in CRITERIA:
                    human_score = float(row[SCORE_COLUMNS[criterion]])
                    results[condition][criterion].append(scores[criterion])
                    mlflow.log_metric(f"predicted_{criterion}", scores[criterion])
                    mlflow.log_metric(f"human_{criterion}", human_score)
            with cache_path.open("a", encoding="utf-8") as cache_file:
                cache_file.write(json.dumps({"key": key, "scores": scores}) + "\n")

    with mlflow.start_run(run_name="development_qwk_all_essays"):
        mlflow.set_tag("run_type", "aggregate_qwk")
        mlflow.log_param("essay_count", len(data))
        for condition in conditions:
            mlflow.set_tag(f"condition_{condition}", condition)
            for criterion in CRITERIA:
                human = pd.to_numeric(data[SCORE_COLUMNS[criterion]], errors="raise").astype(float).tolist()
                qwk = quadratic_weighted_kappa(human, results[condition][criterion])
                mlflow.log_metric(f"{condition}_qwk_{criterion}", qwk)


if __name__ == "__main__":
    main()
