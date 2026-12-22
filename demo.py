import json
import os
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from schemas_pkg.schemas import CRITERIA
from utility.scoring import build_prompt, request_with_retry


ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")
PROMPT_PATH = ROOT / "prompts" / "prompt.txt"
RUBRIC_PATH = ROOT / "prompts" / "ell_rubrics.json"
TERMS_PATH = ROOT / "prompts" / "key_terms.txt"


def read_csv(upload) -> pd.DataFrame:
    """Read an uploaded CSV, trying common text encodings."""
    raw = upload.getvalue()
    for encoding in ("utf-8-sig", "utf-8", "cp1252"):
        try:
            from io import BytesIO

            return pd.read_csv(BytesIO(raw), encoding=encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError("Could not decode this CSV. Save it as UTF-8 and try again.")


def main() -> None:
    st.set_page_config(page_title="ELL Writing Scorer", page_icon="📝", layout="wide")
    st.title("ELL Writing Scorer")
    st.write("Score one essay or a CSV with the project rubric, then compare predictions with human ratings.")

    with st.sidebar:
        st.header("Model endpoint")
        model_url = st.text_input("Endpoint URL", value=os.getenv("MODEL_URL", ""), help="The app posts to this URL with /score appended.")
        api_key = st.text_input("API key", value=os.getenv("MODEL_API_KEY", ""), type="password")
        st.caption("Credentials are used for this session only. Configure MODEL_URL and MODEL_API_KEY in .env to prefill these fields.")

    mode = st.radio("Input type", ["Paste text", "Upload CSV"], horizontal=True)
    essays: list[dict] = []

    if mode == "Paste text":
        text = st.text_area("Essay text", height=240, placeholder="Paste an essay here…")
        with_human = st.checkbox("I have human scores for this essay")
        human = {}
        if with_human:
            cols = st.columns(4)
            for i, criterion in enumerate(CRITERIA):
                human[criterion] = cols[i % 4].number_input(
                    criterion, min_value=1.0, max_value=5.0, value=3.0, step=0.5,
                    key=f"human_{criterion}",
                )
        if text.strip():
            essays = [{"text_id": "1", "text": text.strip(), **{f"human_{c}": human.get(c) for c in CRITERIA}}]
    else:
        upload = st.file_uploader("Choose a CSV file", type=["csv"])
        if upload:
            try:
                frame = read_csv(upload)
                st.dataframe(frame.head(10), use_container_width=True)
                if frame.empty:
                    st.error("The CSV has no rows.")
                else:
                    text_col = st.selectbox("Column containing essay text", options=list(frame.columns), index=(list(frame.columns).index("text") if "text" in frame.columns else 0))
                    id_options = ["(row number)"] + list(frame.columns)
                    id_col = st.selectbox("Optional ID column", options=id_options)
                    for row_num, row in frame.iterrows():
                        item = {"text_id": str(row[id_col]) if id_col != "(row number)" else str(row_num + 1), "text": "" if pd.isna(row[text_col]) else str(row[text_col])}
                        for criterion in CRITERIA:
                            source = next((name for name in (f"human_{criterion}", criterion) if name in frame.columns), None)
                            value = row[source] if source else None
                            item[f"human_{criterion}"] = None if value is None or pd.isna(value) or str(value).strip() == "" else value
                        essays.append(item)
                    essays = [e for e in essays if e["text"].strip()]
                    if not essays:
                        st.warning("No non-empty essays found in the selected column.")
                    else:
                        st.caption(f"Ready to score {len(essays)} non-empty row(s). Human ratings are read from human_<criterion> columns or criterion-named columns when present.")
            except Exception as exc:
                st.error(f"Could not read CSV: {exc}")

    if not essays:
        return
    if st.button("Score with model", type="primary"):
        if not model_url.strip():
            st.error("Enter the model endpoint URL in the sidebar.")
            return
        template = PROMPT_PATH.read_text(encoding="utf-8")
        rubrics = json.loads(RUBRIC_PATH.read_text(encoding="utf-8"))
        terms = TERMS_PATH.read_text(encoding="utf-8").strip()
        rubric_text = json.dumps({c: rubrics[c] for c in CRITERIA}, ensure_ascii=False, indent=2)
        output = []
        progress = st.progress(0, text="Scoring essays…")
        for i, essay in enumerate(essays):
            try:
                prompt = build_prompt(template, rubric_text, terms, essay["text"])
                scores, _ = request_with_retry(prompt, essay["text_id"], model_url.strip(), api_key)
                output.append({**essay, **{f"predicted_{c}": scores[c] for c in CRITERIA}, "error": ""})
            except Exception as exc:
                output.append({**essay, **{f"predicted_{c}": None for c in CRITERIA}, "error": str(exc)})
            progress.progress((i + 1) / len(essays), text=f"Scored {i + 1} of {len(essays)}")

        result = pd.DataFrame(output)
        st.session_state["score_result"] = result

    result = st.session_state.get("score_result")
    if result is None:
        return
    st.subheader("Results")
    errors = result[result["error"] != ""]
    if not errors.empty:
        st.warning(f"{len(errors)} essay(s) could not be scored. See the error column below.")
    st.dataframe(result, use_container_width=True)

    comparisons = []
    for criterion in CRITERIA:
        human_col, predicted_col = f"human_{criterion}", f"predicted_{criterion}"
        valid = result[[human_col, predicted_col]].apply(pd.to_numeric, errors="coerce").dropna()
        if not valid.empty:
            comparisons.append({"Criterion": criterion, "Essays compared": len(valid), "Mean human": valid[human_col].mean(), "Mean predicted": valid[predicted_col].mean(), "Mean absolute error": (valid[human_col] - valid[predicted_col]).abs().mean()})
    if comparisons:
        st.subheader("Human vs predicted scores")
        st.dataframe(pd.DataFrame(comparisons).round(2), hide_index=True, use_container_width=True)
        chart_data = pd.DataFrame(comparisons).set_index("Criterion")[["Mean human", "Mean predicted"]]
        st.bar_chart(chart_data)
    else:
        st.info("No human scores were found. Add human_<criterion> columns to a CSV, or enter them with pasted text, to see a comparison.")

    st.download_button("Download scored CSV", data=result.to_csv(index=False).encode("utf-8-sig"), file_name="scored_essays.csv", mime="text/csv")


if __name__ == "__main__":
    main()
