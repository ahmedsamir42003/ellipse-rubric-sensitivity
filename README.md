# ELLIPSE — Rubric Sensitivity in LLM-Based Essay Scoring

Investigating the impact of rubric availability and semantic alignment on large language model (LLM) scoring of English language learners' essays using the ELLIPSE dataset.

This project was developed as part of the Research Assistant (AI) technical challenge at the Centre for Informatics Science, Nile University.

## Research Question

How do rubric availability and semantic alignment affect the agreement between LLM-generated criterion-level essay scores and human reference scores?

## Experimental Design

The experiment compares three prompting conditions:

| Condition | Description |
|---|---|
| Full Rubric | Original rubric descriptions for all criteria. |
| Names Only | Criterion names without detailed rubric descriptions. |
| Shuffled Rubric | Cohesion and Grammar rubric descriptions are exchanged while the remaining descriptions are unchanged. |

The evaluation uses 150 essays selected through stratified sampling based on human Cohesion–Grammar score differences and overall proficiency, resulting in 450 model evaluations.

All conditions use the same evaluation essays and model configuration.

## Evaluation

The evaluation framework includes:

- Quadratic Weighted Kappa (QWK).
- Mean Absolute Error (MAE).
- Mean signed error and score dispersion.
- Stratified paired bootstrap with 10,000 iterations.
- Holm correction for multiple hypothesis tests.
- Exploratory semantic sensitivity and criterion differentiation analysis.

## Key Findings

| Metric | Full Rubric | Names Only | Shuffled Rubric |
|---|---:|---:|---:|
| Macro QWK | 0.332 | 0.309 | 0.275 |
| MAE | 0.646 | 0.586 | 0.772 |
| Mean signed error | -0.522 | -0.432 | -0.701 |
| Identical criterion scores | 92% | 46% | 100% |

Macro metrics are calculated across the six analytic criteria, excluding Overall.

- Full Rubric achieved the highest descriptive macro QWK, although none of the three primary hypotheses reached statistical significance after Holm correction.
- Names Only achieved the lowest absolute scoring error and exhibited better criterion differentiation.
- Shuffled Rubric produced identical scores across all six analytic criteria for every evaluated essay.
- Human reference scores exhibited identical criterion scores in only 1.33% of essays.

These exploratory findings suggest that conventional agreement metrics alone may obscure limitations in criterion-level LLM assessment.

## Repository Structure

```text
ellipse-rubric-sensitivity/
├── data/                  # Dataset and model predictions
├── notebooks/             # Exploratory data analysis
├── papers/                # Research references
├── src/                   # Experiment and analysis implementation
├── results/               # Evaluation and statistical results
├── main.py                # Main entry point
├── PRE-REGISTRATION.md    # Research protocol and hypotheses
├── requirements.txt       # Python dependencies
├── pyproject.toml         # Project configuration
└── README.md
```

## Installation

```bash
git clone https://github.com/ahmedsamir42003/ellipse-rubric-sensitivity.git
cd ellipse-rubric-sensitivity

python -m venv .venv
```

Activate the virtual environment.

Linux/macOS:

```bash
source .venv/bin/activate
```

Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Reproducibility

The experiment follows a paired evaluation design with a fixed random seed of 52.

Saved model predictions allow evaluation metrics, hypothesis tests, and semantic sensitivity analyses to be reproduced without additional LLM inference.

See [PRE-REGISTRATION.md](PRE-REGISTRATION.md) for the detailed research protocol, hypotheses, sampling strategy, experimental controls, and protocol amendments.

## Dataset

This research uses the English Language Learner Insight, Proficiency and Skills Evaluation (ELLIPSE) corpus.

The dataset contains essays evaluated by human raters across six analytic criteria:

- Cohesion
- Syntax
- Vocabulary
- Phraseology
- Grammar
- Conventions

Overall scores are analyzed separately as a secondary outcome.

## Limitations

- Computational constraints reduced the planned evaluation sample to 150 essays.
- Findings are limited to the evaluated model, dataset, prompting configuration, and selected rubric manipulation.
- Balanced stratified sampling does not reproduce the natural corpus distribution.
- Semantic sensitivity analyses are exploratory.
- Non-significant results do not establish equivalence between prompting conditions.

## Author

**Ahmed Samir**
