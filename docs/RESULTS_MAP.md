# Results map

The repository distinguishes source data, recorded outputs and derived interpretations.

| Evidence | Location | Purpose |
|---|---|---|
| Split manifests and duplicate audit | `artifact/data/phase3/` | Defines the train, validation and locked-test partitions |
| Frozen test predictions | `artifact/results/raw/locked_test_v1/*_ensemble_predictions.csv` | Image-level predictions for each recorded arm and perturbation |
| Frozen metrics | `artifact/results/derived/locked_test_v1_metrics.json` | Accuracy, macro-F1 and per-class metrics used in the manuscript |
| Explanation records | `artifact/results/audits/locked_test_v1_explanations/` | Grad-CAM, region-SHAP and explanation checks |
| Training and validation records | `artifact/results/raw/phase4/` and `artifact/results/raw/phase7/` | Model-selection and seed-level records |
| Model and metric implementation | `artifact/qgraph_xai/` | Reusable data, model, metric and explanation code |
| Manuscript source | `manuscript/` | LaTeX source and included figure assets |

The principal locked-test comparison is B8 versus B2. Other arms are component and control analyses; they are not independent claims of clinical superiority.
