# Results map

The repository distinguishes source data, recorded outputs and derived interpretations.

| Evidence | Location | Purpose |
|---|---|---|
| Split manifests and duplicate audit | `artifact/data/phase3/` | Defines the train, validation and locked-test partitions |
| Frozen test predictions | `artifact/runs/locked_test_v1/*_ensemble_predictions.csv` | Image-level predictions for each recorded arm and perturbation |
| Frozen metrics | `artifact/runs/locked_test_v1/metrics.json` | Accuracy, macro-F1 and per-class metrics used in the manuscript |
| Explanation records | `artifact/runs/locked_test_v1/explanations/` | Grad-CAM, region-SHAP and explanation checks |
| Training and validation records | `artifact/runs/phase4/` and `artifact/runs/phase7/` | Model-selection and seed-level records |
| Model and metric implementation | `artifact/qgraph_xai/` | Reusable data, model, metric and explanation code |
| Manuscript source | `manuscript/` | LaTeX source and included figure assets |

The principal locked-test comparison is B8 versus B2. Other arms are component and control analyses; they are not independent claims of clinical superiority.
