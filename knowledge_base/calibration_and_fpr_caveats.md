# Probability Calibration & False-Positive Rate (FPR) Caveats

## Why Calibration Matters
Raw model outputs—especially from class-weighted models like weighted Logistic Regression or PyTorch MLP—can overestimate fraud probabilities. Finiq applies **isotonic calibration** fitted strictly on the chronological validation split so risk scores map more closely to real-world fraud frequencies.

## Operational Risk Tiers (LightGBM Calibrated Score)
- **High (`>= 0.70`):** Elevated likelihood of suspicious activity; prioritize for immediate manual review or step-up challenge.
- **Medium (`0.40 – 0.69`):** Mixed signals; review SHAP drivers, SQL history, and graph cluster before deciding.
- **Low (`< 0.40`):** Below standard escalation cutoff; monitor passively unless linked to a confirmed fraud cluster.

## Model Limitations & Subgroup FPR Caveats
- **Class imbalance (~3.5% fraud):** Even at a low overall FPR (`1.37%` on LightGBM test split), legitimate transactions vastly outnumber fraud, so many flagged alerts remain false positives.
- **Sparse graph overlap:** On the 50K chronological sample, graph features and GraphSAGE provide *contextual ring evidence*, while tabular LightGBM remains the strongest standalone scorer (`0.4778` PR-AUC vs. `0.4706` LightGBM+Graph and `0.2965` GraphSAGE).
- **Subgroup fairness:** Investigators should audit whether FPR differs across card networks (`card4`), product codes (`ProductCD`), or device availability (`has_identity`) rather than assuming uniform error rates.
