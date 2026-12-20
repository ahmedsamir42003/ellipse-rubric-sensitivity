# Investigating Rubric Sensitivity in LLM-Based Essay Scoring

**Author:** Ahmed Samir  
**Dataset:** ELLIPSE  
**Date:** December 20, 2026  
**Version:** 0.1  
**Status:** Initial research protocol — before main experimental evaluation

## 1. Research Question and Motivation

### Research Question

How do rubric availability and semantic alignment affect the agreement between LLM-generated criterion-level essay scores and human reference scores on the ELLIPSE dataset?

### Motivation

Large language models have demonstrated potential in automated essay scoring. However, providing detailed scoring rubrics does not consistently improve agreement with human evaluators.

This raises the question of whether LLMs actively use the semantic information provided in scoring rubrics or primarily rely on their existing knowledge of writing quality and assessment criteria.

This study investigates both the effectiveness of correct rubric information and the behavioral sensitivity of LLMs to semantically misaligned rubric instructions.

## 2. Literature Review and Research Gap

Previous studies have investigated the relationship between rubric information and automated essay scoring performance.

- **Do We Need a Detailed Rubric for Automated Essay Scoring Using Large Language Models?** reports that increasing rubric detail does not consistently produce substantial improvements in scoring agreement.
- **LLM Essay Scoring Under Holistic and Analytic Rubrics: Prompt Effects and Bias** demonstrates that rubric effectiveness varies across models, datasets, and assessment settings.
- **Unleashing Large Language Models’ Proficiency in Zero-shot Essay Scoring** demonstrates that the structure of the scoring task, including independent trait evaluation, can influence scoring performance.

### Research Gap

While the reviewed studies investigate rubric availability, rubric detail, and scoring task structure, they do not directly isolate the effect of semantic misalignment between criterion names and their corresponding rubric descriptions.

This study introduces a controlled rubric manipulation in which two criterion descriptions are exchanged while the remaining criteria are preserved.

The experiment distinguishes the effect of providing rubric information from the effect of providing semantically aligned rubric information.

## 3. Experimental Design

Each essay will be evaluated under three experimental conditions.

| Condition | Description |
|---|---|
| A — Full Rubric | Original criterion names and corresponding rubric descriptions. |
| B — Names Only | Criterion names and scoring scale without detailed rubric descriptions. |
| C — Shuffled Rubric | Original criterion names with the Cohesion and Grammar rubric descriptions exchanged. The remaining four criterion descriptions are unchanged. |

A paired experimental design will be used, with identical essays evaluated under all three conditions.

Each evaluation will be performed independently to prevent information from one condition influencing another.

## 4. Research Hypotheses

### H0 — Null Hypothesis

There is no difference in macro-average criterion-level QWK between the three experimental conditions.

### H1 — Rubric Availability

Scoring agreement differs between the Full Rubric and Names Only conditions.

This hypothesis is non-directional because previous research reports mixed effects of detailed rubric information.

### H2 — Semantic Alignment

The Full Rubric condition achieves higher mean scoring agreement than the Shuffled Rubric condition across the two manipulated criteria.

### H3 — Criterion-Specific Sensitivity

The reduction in scoring agreement between the Full Rubric and Shuffled Rubric conditions is greater, on average, for the two manipulated criteria than for the four unchanged criteria.

### Exploratory Hypothesis — Aggregate Score Stability

Exchanging criterion descriptions may affect individual criterion scores while producing smaller changes in the derived average score across the six criteria.

This analysis is exploratory and does not assume that the derived average is equivalent to the official Overall score.

### Expected Outcomes

The experiment aims to provide evidence about:

- Whether correct rubric information improves or reduces scoring agreement.
- Whether semantically misaligned rubric information changes scoring decisions.
- Whether the effects of rubric manipulation remain localized to the manipulated criteria.

These expectations represent research hypotheses rather than established findings.

## 5. Experimental Variables

### Independent Variable

Rubric condition, with three categorical levels:

- Full Rubric.
- Names Only.
- Shuffled Rubric.

### Dependent Variables

- Agreement between predicted and human reference scores.
- Absolute scoring error.
- Systematic scoring bias.
- Changes in criterion-level predictions following rubric manipulation.
- Predicted score dispersion.

### Controlled Variables

The following factors will remain consistent across experimental conditions:

- Essay text and essay identifiers.
- Model architecture and version.
- Scoring scale.
- Criterion names and order.
- Prompt structure outside the rubric manipulation.
- Output format.
- Generation settings.
- Scoring task structure.
- Output validation and retry policy.

Other dataset characteristics, including essay length, grade, gender, race/ethnicity, and socioeconomic status, will be treated as descriptive variables.

## 6. Dataset and Exploratory Data Analysis

The study uses the ELLIPSE dataset, containing 6,482 essays in the combined available corpus.

Each essay contains aggregated human reference scores for six assessment criteria:

- Cohesion.
- Syntax.
- Vocabulary.
- Phraseology.
- Grammar.
- Conventions.

Scores range from 1 to 5 in increments of 0.5, resulting in nine valid score categories.

The exploratory data analysis examined:

- Data quality and completeness.
- Score distributions.
- Descriptive statistics.
- Inter-criterion correlations.
- Pairwise score differences.
- Essay length.

The EDA was conducted before the main experimental evaluation and informed the selection of manipulated criteria and the sampling methodology.

## 7. Selection of Manipulated Criteria

Cohesion and Grammar were selected based on their conceptual distinction and the exploratory analysis.

| Statistic | Value |
|---|---:|
| Pearson correlation | 0.628 |
| Mean absolute score difference | 0.449 |
| Identical reference scores | 32.475% |
| Absolute difference of at least 1 point | 20.179% |

Among the six assessment criteria, this pair exhibits the lowest Pearson correlation and the highest mean absolute score difference.

Cohesion primarily concerns the organization and connection of ideas, whereas Grammar concerns grammatical accuracy.

Their conceptual and empirical differences make them suitable for investigating whether exchanging rubric descriptions produces observable changes in criterion-level predictions.

The selection was data-informed and was established before conducting the main LLM evaluation.

## 8. Sampling Methodology

Due to computational constraints, the study will use balanced stratified random sampling without replacement.

The objective is to construct an informative evaluation benchmark covering different scoring scenarios rather than reproduce the natural distribution of the original corpus.

### Primary Stratification Variable

The signed difference between the human reference scores for Cohesion and Grammar:

D = Cohesion − Grammar

| Group | Definition |
|---|---|
| G1 | D ≤ −1 |
| G2 | D = −0.5 |
| G3 | D = 0 |
| G4 | D = 0.5 |
| G5 | D ≥ 1 |

The signed difference preserves both the magnitude and direction of the score difference.

Essays with larger differences provide informative cases for detecting potential score-swapping behavior, while essays with identical scores provide comparison cases.

### Secondary Stratification Variable

Overall human proficiency:

| Group | Overall score |
|---|---|
| Low | 1–2.5 |
| Medium | 3–3.5 |
| High | 4–5 |

Combining the two stratification variables produces 15 strata.

An equal number of essays will be randomly selected from each stratum.

### Sample Configuration

| Parameter | Value |
|---|---:|
| Available corpus | 6,482 |
| Evaluation sample | 600 |
| Number of strata | 15 |
| Evaluation essays per stratum | 40 |
| Development sample | 60 |
| Random seed | 52 |

The sample size is a practical design choice motivated by computational constraints and balanced experimental coverage, rather than a formal statistical power calculation.

Development essays used for prompt refinement, pipeline validation, and computational benchmarking will be excluded from the final evaluation sample.

The final evaluation sample will remain identical across all three experimental conditions.

Stratum availability and essay identifier uniqueness will be verified before sampling.

Human reference scores and demographic metadata will not be included in the model prompts.

## 9. Model Selection and Generation Settings

The experiment will use an instruction-tuned, open-weight language model hosted in a Google Colab environment.

| Parameter | Configuration |
|---|---|
| Model | To be finalized during development |
| Inference framework | Hugging Face Transformers |
| Decoding | Deterministic greedy decoding |
| Sampling | Disabled |
| Maximum input length | Initially planned at 4,096 tokens |
| Quantization | To be determined based on available resources |
| Batch size | To be determined through benchmarking |

The selected model must support instruction-following and structured score generation.

The exact model identifier, revision, context limit, generation configuration, and software environment will be documented before the main evaluation.

The model and generation settings will remain fixed across experimental conditions.

## 10. Evaluation Metrics

### Primary Metric — Quadratic Weighted Kappa

Quadratic Weighted Kappa (QWK) will measure agreement between predicted and human reference scores while accounting for the ordinal nature of the scoring scale.

QWK will be calculated independently for each criterion using the nine valid score categories.

The primary aggregate metric will be the unweighted mean of the six criterion-level QWK values.

### Secondary Metrics

**Mean Absolute Error (MAE):** Measures the average absolute difference between predicted and human reference scores.

**Mean Signed Error:** Measures systematic overestimation or underestimation of human reference scores.

**Score Dispersion:** Compares the standard deviation of predicted scores with that of human reference scores to investigate potential score compression or expansion.

### Semantic Sensitivity Analysis

Prediction changes between the Full Rubric and Shuffled Rubric conditions will be examined, with particular attention to:

- Changes in Cohesion and Grammar predictions.
- Changes in the four unchanged criteria.
- Whether prediction changes follow the direction expected from exchanging rubric descriptions.
- Whether rubric sensitivity varies across the five signed-difference groups.

The exact operational definition of directional semantic sensitivity will be finalized during development and documented before the main evaluation.

## 11. Statistical Analysis

Statistical comparisons will preserve the paired nature of the experimental design.

The planned analysis includes:

- Criterion-level and macro-average QWK comparisons.
- Paired bootstrap confidence intervals for differences between experimental conditions.
- Comparisons between manipulated and unchanged criteria.
- Exploratory subgroup analysis across signed-difference and proficiency groups.

The same resampled essay identifiers will be used across experimental conditions during paired bootstrapping.

The exact hypothesis testing procedure, number of bootstrap iterations, confidence level, significance threshold, multiple-comparison correction, and bootstrap stratification strategy will be finalized before the main evaluation.

## 12. Output Validation and Exclusion Policy

Model outputs will be validated against a predefined structured output schema.

Each prediction must contain all six criterion scores, with each score belonging to the valid scoring scale.

The handling of malformed outputs, missing criteria, invalid scores, retries, input truncation, and failed predictions will be established during development.

Raw model outputs, parsed predictions, validation failures, and retry information will be recorded.

Any exclusions will be reported transparently. Primary paired comparisons will use a common set of successfully evaluated essays across all three conditions.

Condition-specific failure rates will also be reported to identify potential selection bias resulting from exclusions.

## 13. Known Limitations

1. The study uses a single dataset, limiting generalizability to other essay-scoring settings.

2. Balanced sampling deliberately changes the original distribution of essay proficiency and criterion-score differences. Aggregate agreement metrics therefore describe the constructed evaluation benchmark rather than the natural ELLIPSE distribution.

3. The semantic manipulation involves only one criterion pair. Results may not generalize to other rubric permutations.

4. Individual human ratings are not used for inter-rater agreement analysis due to unresolved identifier-matching and adjudication-status uncertainties. Aggregated human reference scores are used instead.

5. The selection of manipulated criteria was informed by exploratory analysis of the available dataset.

6. Computational constraints may limit the number of models, essays, and repeated inference runs.

7. Agreement with human reference scores does not establish human-equivalent assessment ability.

8. Behavioral sensitivity to rubric manipulation does not directly establish the model's internal reasoning mechanism.

9. Differences between the Full Rubric and Names Only conditions may reflect both rubric content and prompt length.

10. Potential exposure of the selected model to publicly available ELLIPSE data during pretraining cannot be ruled out.

## 14. Protocol Amendments

This document represents the initial research protocol and will be committed to the GitHub repository before conducting the main evaluation.

Technical decisions that remain unresolved will be finalized using the separate development sample.

Any changes resulting from computational benchmarking or development experiments will be recorded as dated amendments, including the justification for each change.

The final protocol will be established before inspecting the main experimental results.

Changes made after observing the main experimental results will be explicitly identified as post-hoc decisions.

## 15. Reproducibility

The repository will contain:

- Exploratory data analysis.
- Experimental configuration.
- Sampling code and selected essay identifiers.
- Rubric definitions.
- Prompt templates.
- Inference pipeline.
- Evaluation and statistical analysis code.
- Experimental results.
- Reproduction instructions.

Model versions, random seeds, software dependencies, generation settings, and relevant hardware information will be recorded.

## References

1. Lui and Yoshida. *Do We Need a Detailed Rubric for Automated Essay Scoring Using Large Language Models?*
2. Kucia, Chakraborty, and Wróblewska. *LLM Essay Scoring Under Holistic and Analytic Rubrics: Prompt Effects and Bias.* arXiv:2604.00259, 2026.
3. Lee et al. *Unleashing Large Language Models’ Proficiency in Zero-shot Essay Scoring.* Findings of EMNLP, 2024.
4. Original ELLIPSE dataset publication.

