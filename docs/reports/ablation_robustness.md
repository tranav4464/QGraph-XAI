# Phase 9 â€” Ablation, Shortcut, Robustness, and Explainability Synthesis

## Status

**COMPLETE.** This report synthesizes the preregistered locked-test outputs without changing model selection or test metrics.

## Inputs and integrity

- Locked evaluation: `results/derived/locked_test_v1_metrics.json`
- Frozen B8 explanations: `results/audits/locked_test_v1_explanations/report.json`
- Independent explanation audit: `results/audits/locked_test_v1_explanations/independent_audit.json`
- Validation/test split and source hashes were checked by the evaluation and audit scripts.
- Test evaluation used 1,200 real Kvasir v2 test images; no post-test model selection was performed.

## Main component evidence

| Arm | Test accuracy | Test macro-F1 |
|---|---:|---:|
| B2 primary nonquantum comparator | 92.50% | 92.48% |
| A2 integrated candidate | 92.25% | 92.23% |
| B8 QNN arm | 91.42% | 91.40% |
| B6 graph arm | 89.92% | 89.88% |

The integrated candidate does not outperform the frozen B2 comparator on the locked test set. The four-qubit QNN and graph components therefore do not support a positive performance-gain claim under this protocol.

## Robustness evidence

For B8, overlay masking reduced macro-F1 from 91.40% to 89.08%; an equal-area mask reduced it to 89.26%. Brightness and contrast edits produced changes between âˆ’0.44 and +0.10 percentage points. These are sensitivity observations, not proof of clinical lesion localization or causal feature use.

## Explainability evidence

- 24 deterministic frozen test cases were covered.
- Three frozen B8 seed models were analyzed.
- 119 target-specific Grad-CAM/SHAP artifacts were generated.
- Independent audit: **PASS** for integrity, finite values, hash consistency, target/logit consistency, and numerical checks.
- 117 SHAP maps fell below the predeclared stability threshold; one Grad-CAM map failed the predeclared randomization criterion.

Therefore, explanations are retained as technical attribution diagnostics only. They do not establish clinically valid lesion localization.

## Claim-by-claim verdict

| Abstract claim/design | Verdict |
|---|---|
| Eight-class Kvasir v2 classification | Supported as implemented |
| Transfer learning with EfficientNetB3/ResNet50 | Implemented and evaluated |
| Graph relational reasoning improves performance | Not supported by locked comparison |
| Four-qubit QNN improves decision boundaries | Not supported by locked comparison |
| Grad-CAM and SHAP provide reliable explanations | Numerical integrity supported; stability/clinical faithfulness not supported |
| 98.2% accuracy / 97.8% F1 / 4.5% gain | Not reproduced; must not be reported as this study's result |

## Phase 9 decision

**PROCEED with an evidence-corrected manuscript.** The paper must present the study as a rigorous negative/null component finding and reproducible benchmark unless a separately approved development cycle produces improvements under a new locked protocol. Do not claim quantum advantage, clinical localization, or the abstract's unverified scores.

## Handoff to Phase 10

Use the locked metrics, paired contrasts, robustness tables, explanation report, and audit as immutable inputs. Write the manuscript and notebook from these artifacts, explicitly reporting null/negative findings and dataset limitations.


