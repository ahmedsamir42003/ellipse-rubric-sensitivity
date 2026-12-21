import json
import math
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

from schemas_pkg.schemas import CRITERIA, Scores


def criterion_rubric(rubrics: dict, criteria: list[str]) -> str:
    return json.dumps({name: rubrics[name] for name in criteria}, ensure_ascii=False, indent=2)


def make_conditions(rubrics: dict, terms: str) -> dict[str, dict[str, str]]:
    names = list(CRITERIA)
    full = criterion_rubric(rubrics, names)
    shuffled_rubrics = dict(rubrics)
    shuffled_rubrics["Cohesion"], shuffled_rubrics["Grammar"] = (
        rubrics["Grammar"],
        rubrics["Cohesion"],
    )
    return {
        "full_rubric": {"rubric": full, "terms": terms},
        "names_only": {"rubric": ", ".join(names), "terms": ""},
        "shuffled_rubric": {
            "rubric": criterion_rubric(shuffled_rubrics, names),
            "terms": terms,
        },
    }


def build_prompt(template: str, rubric: str, terms: str, essay: str) -> str:
    return (
        template.replace("{rubric}", rubric)
        .replace("{terms}", terms)
        .replace("{essay}", essay)
    )


def normalize_score(value: object, criterion: str, essay_id: str) -> float:
    """Clamp a numeric score to 1–5 and round it to the nearest half point."""
    try:
        score = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid {criterion} score {value!r} for essay {essay_id}.") from exc
    if not math.isfinite(score):
        raise ValueError(f"Invalid {criterion} score {value!r} for essay {essay_id}.")
    score = min(5.0, max(1.0, score))
    return 1.0 + math.floor((score - 1.0) * 2.0 + 0.5) / 2.0


def request_scores(prompt: str, essay_id: str, model_url: str, api_key: str) -> tuple[dict, str]:
    """Post a condition-specific prompt and validate the returned scores."""
    url = model_url.rstrip("/") + "/score"
    body = json.dumps({"essay_id": str(essay_id), "text": prompt}).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["X-API-Key"] = api_key
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            response_text = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        message = f"Scoring endpoint returned HTTP {exc.code}: {detail[:500]}"
        if exc.code >= 500:
            raise ConnectionError(message) from exc
        raise RuntimeError(message) from exc

    payload = json.loads(response_text)
    raw_model_text = payload.get("text", response_text) if isinstance(payload, dict) else response_text
    match = re.search(r"\{.*\}", raw_model_text, flags=re.DOTALL)
    if not match:
        raise ValueError(
            f"No JSON score object returned for essay {essay_id}: {raw_model_text[:500]}"
        )
    try:
        raw_scores = json.loads(match.group(0))
        scores = {
            criterion: normalize_score(raw_scores[criterion], criterion, essay_id)
            for criterion in CRITERIA
        }
        scores = Scores.model_validate(scores).model_dump()
    except Exception as exc:
        raise ValueError(f"Invalid score response for essay {essay_id}: {exc}") from exc
    return scores, raw_model_text


def request_with_retry(
    prompt: str, essay_id: str, model_url: str, api_key: str, attempts: int = 3
) -> tuple[dict, str]:
    """Retry timeouts, connection errors, and server errors."""
    for attempt in range(1, attempts + 1):
        start = time.time()
        try:
            result = request_scores(prompt, essay_id, model_url, api_key)
            print(f"{essay_id}: scored in {time.time() - start:.1f}s", flush=True)
            return result
        except OSError as exc:
            print(f"{essay_id}: attempt {attempt} failed: {exc}", flush=True)
            if attempt == attempts:
                raise
            time.sleep(10)


def quadratic_weighted_kappa(human: list[float], predicted: list[float]) -> float:
    """Compute QWK over the valid half-point scale (1 through 5)."""
    scale = [1 + 0.5 * i for i in range(9)]
    index = {score: i for i, score in enumerate(scale)}
    observed = [[0.0] * len(scale) for _ in scale]
    for actual, guess in zip(human, predicted):
        observed[index[float(actual)]][index[float(guess)]] += 1

    count = len(human)
    if count == 0:
        return float("nan")
    actual_hist = [sum(row) for row in observed]
    guess_hist = [sum(observed[i][j] for i in range(len(scale))) for j in range(len(scale))]
    numerator = denominator = 0.0
    for i in range(len(scale)):
        for j in range(len(scale)):
            weight = ((i - j) / (len(scale) - 1)) ** 2
            numerator += weight * observed[i][j]
            denominator += weight * actual_hist[i] * guess_hist[j] / count
    return 1.0 - numerator / denominator if denominator else float("nan")


def load_cache(path: Path) -> dict[str, dict]:
    """Read scores saved by earlier runs of the same experiment."""
    if not path.exists():
        return {}
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    return {record["key"]: record["scores"] for record in records}
