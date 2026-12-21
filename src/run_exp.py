import hashlib
import json
import os
import sys
from pathlib import Path


import pandas as pd
from dotenv import load_dotenv


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utility.scoring import CRITERIA, build_prompt, make_conditions, request_with_retry


DATA_PATH = ROOT / "data" / "evaluation_data" / "eval.csv"
OUTPUT_PATH = ROOT / "data"  / "output.csv"
PROMPT_PATH = ROOT / "prompts" / "prompt.txt"
RUBRIC_PATH = ROOT / "prompts" / "ell_rubrics.json"
TERMS_PATH = ROOT / "prompts" / "key_terms.txt"

OUTPUT_COLUMNS = [
    "text_id",
    "text",
    "condition",
    "prompt_hash",
    *[f"predicted_{criterion}" for criterion in CRITERIA],
    *[f"human_{criterion}" for criterion in CRITERIA],
    "model_output",
]



def append_output(record: dict) -> None:
    """Persist each completed essay-condition result as an append-only CSV row."""
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    needs_header = not OUTPUT_PATH.exists() or OUTPUT_PATH.stat().st_size == 0
    with OUTPUT_PATH.open("a", encoding="utf-8", newline="") as output_file:
        pd.DataFrame([record], columns=OUTPUT_COLUMNS).to_csv(
            output_file, index=False, header=needs_header
        )
        output_file.flush()
        os.fsync(output_file.fileno())




def main() -> None:
    load_dotenv(ROOT / ".env")
    model_url = os.environ["MODEL_URL"]
    api_key = os.environ.get("MODEL_API_KEY", "")

    data = pd.read_csv(DATA_PATH)
    template = PROMPT_PATH.read_text(encoding="utf-8")
    rubrics = json.loads(RUBRIC_PATH.read_text(encoding="utf-8"))
    terms = TERMS_PATH.read_text(encoding="utf-8").strip()
    conditions = make_conditions(rubrics, terms)

    cached: dict[tuple[str, str, str], dict] = {}
    if OUTPUT_PATH.exists() and OUTPUT_PATH.stat().st_size > 0:
        existing = pd.read_csv(OUTPUT_PATH, dtype={"text_id": str})
        missing_columns = set(OUTPUT_COLUMNS) - set(existing.columns)
        if missing_columns:
            raise ValueError(
                f"Existing {OUTPUT_PATH.name} is missing columns: {sorted(missing_columns)}"
            )
        for record in existing.to_dict(orient="records"):
            key = (str(record["text_id"]), str(record["condition"]), str(record["prompt_hash"]))
            cached[key] = record

    for _, row in data.iterrows():
        essay_id = str(row["text_id_kaggle"])
        essay = str(row["full_text"])
        human_scores = {criterion: float(row[criterion]) for criterion in CRITERIA}

        for condition, parts in conditions.items():
            prompt = build_prompt(template, parts["rubric"], parts["terms"], essay)
            prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]
            cache_key = (essay_id, condition, prompt_hash)

            if cache_key in cached:
                print(f"{essay_id} [{condition}]: found in output.csv cache", flush=True)
                continue

            print(f"{essay_id} [{condition}]: sending {len(prompt)} characters", flush=True)
            scores, raw_output = request_with_retry(prompt, essay_id, model_url, api_key)
            record = {
                "text_id": essay_id,
                "text": essay,
                "condition": condition,
                "prompt_hash": prompt_hash,
                **{f"predicted_{criterion}": scores[criterion] for criterion in CRITERIA},
                **{f"human_{criterion}": human_scores[criterion] for criterion in CRITERIA},
                "model_output": raw_output,
            }
            append_output(record)
            cached[cache_key] = record


if __name__ == "__main__":
    main()
