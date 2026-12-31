# Paste everything below into Antigravity

You are helping me turn my credit card fraud repository into an honest, reproducible study.
I have added fraud_pipeline.py, requirements.txt, README.md and ATTRIBUTION.md.

Research question: do conclusions about which model and imbalance method is best change
between random and chronological evaluation, and between PR-AUC and monetary cost?

## Rules
- Do not copy code or text from other notebooks, papers or blogs. Write in your own words.
- Cite every borrowed idea or dataset. Never invent a citation, DOI, number or result.
  If you cannot open and verify a source, mark it UNVERIFIED.
- Never claim "first" or "novel". List the closest prior work and say how mine differs.
- Every number in the text must come from a file produced by code in this repo.
- Never tune on test data. Fit scalers and resamplers on training data only.
- Report results that are negative or inconclusive as they are.
- Show me a plan and wait for approval before deleting or moving any file.

## Tasks, one at a time, stopping after each for review
1. Read the code. Look for leakage and bugs, and add tests for: no time overlap between
   chronological splits, SMOTE never touching validation or test, threshold chosen on validation.
2. Move the old notebooks to archive/ and check ATTRIBUTION.md against the original sources.
3. Run the pipeline on the real creditcard.csv and show me results/summary.csv.
4. Add experiments: (a) review cost of 1, 5, 10 and 25 EUR; (b) rolling-origin evaluation
   in time order; (c) Kendall's tau between model rankings across protocols and metrics;
   (d) paired bootstrap intervals for differences between models; (e) a clearly labelled
   leaky baseline (SMOTE before splitting) to measure the inflation.
5. Make figures from the result files: precision-recall curves, cost against review cost,
   ranking changes across protocols, SHAP summary for the best tree model.
6. Do a literature search. Start with these and verify each one:
   - Dal Pozzolo et al., "Credit card fraud detection: a realistic modeling and a novel
     learning strategy", IEEE TNNLS, 2018
   - Hayat and Magnier, "Data leakage and deceptive performance...", Mathematics 13(16), 2025,
     doi:10.3390/math13162563
   - Chawla et al., "SMOTE: Synthetic Minority Over-sampling Technique", JAIR, 2002
   - Kapoor and Narayanan on leakage and the reproducibility crisis in ML-based science
7. Draft the paper: abstract, introduction, related work, data, method, results,
   limitations, conclusion. Cite my own 2019 report (doi:10.13140/RG.2.2.22851.35361/1),
   say what has changed since, and do not reuse its text without saying so.
8. Final check: list every claim with its supporting result file or citation.
