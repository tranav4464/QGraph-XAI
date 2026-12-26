# QGraph-XAI internal reproducibility notes

Author and project records retained outside the manuscript PDF.

## Claim-to-artifact traceability and supplementary package

| Claim or procedure | Authoritative artifact | Status |
|---|---|---|
| Archive, quarantine, locked duplicate groups | [Archived Phase 3 report](archive/phase_reports/dataset_integrity.md), `data/phase3/split_lock.json`, `scripts/verify_data_split.py` | Verified |
| Real-image shape/gradient/resource mechanics | [Archived Phase 4 report](archive/phase_reports/baseline_experiments.md), `results/raw/phase4/`, [archived Phase 6 report](archive/phase_reports/quantum_circuit.md) | Verified mechanics only |
| Validation-only arm selection and frozen scope | `configs/pretest_evaluation_freeze.json`, [validation-freeze script](../scripts/freeze_validation_selection.py), Phase 4â€“7 reports | Completed before test access; selection evidence is preserved with configuration and source hashes. |
| Architecture, graph, circuit and results figures | [figure/source builder](build_model_showcase_notebook.py), [method-figure script](figures/generate_method_figures.py) | Source code and frozen artifacts identified; regeneration status recorded in the Phase 11 figure audit |
| Reproducible notebook regeneration and development execution | `tools/build_reproducibility_notebook.py`, `tools/verify_notebook_execution.py` and the companion notebook | The companion executes its selected reproducibility checks using real training-split images. Execution logs are generated locally and are not part of the frozen result package. Final manuscript tables are sourced from frozen JSON rather than regenerated during narrative writing. |
| Arm-level validation selection and primary comparator | [freeze script](../scripts/freeze_validation_selection.py), `configs/pretest_evaluation_freeze.json` | Verified; B2 primary comparator |
| One-time test metrics, paired interval and robustness | [locked evaluator](evaluate_locked_test.py), `results/derived/locked_test_v1_metrics.json` | Verified |
| Final Grad-CAM and SHAP interpretation | [explanation code](qgraph_xai/explain.py), `results/audits/locked_test_v1_explanations/report.json`, independent audit | Verified integrity; observed stability results bound interpretation |
| References | [BibTeX](../literature/qgraph_xai_references.bib), [source verification log](bibliography_verification.md) | Core citations checked |

The supplementary reproducibility package should include the locked manifests/hashes, exact configurations, run logs and run records, per-image predictions, figure-generation code, environment lock, real-image implementation checks, the executable companion notebook, and instructions for regenerating computationally intensive steps. Release locations and any checkpoint-distribution terms must be finalized truthfully before submission.

## Supplementary reproducibility and implementation details

| Item | Required evidence | Current local artifact | Submission action |
|---|---|---|---|
| Dataset provenance | Official source, archive hash, license/terms | `phase_3_dataset_data_integrity_report.md`, `data/phase3/split_lock.json` | Recheck terms and cite official page. |
| Split integrity | Train/validation/test manifests, duplicate-group decision, hashes | `data/phase3/*_manifest.csv`, `verify_data_split.py` | Deposit or provide controlled access consistent with the license. |
| Model specification | Source code, arm definitions, parameter/circuit description | `qgraph_xai/models.py`, Phase 5â€“7 reports | Tag a release only after final authorship/licensing review. |
| Training selection | Validation outputs, selection rule, freeze manifest | `configs/pretest_evaluation_freeze.json`, freeze/evaluation scripts | Include the no-post-test-selection statement in supplement. |
| Test outputs | Per-arm predictions, metrics, paired contrasts | `results/derived/locked_test_v1_metrics.json` | Preserve immutable checksums and release policy. |
| Explanation audit | Case rule, background set, generated reports, audit results | `configs/explanation_protocol.json`, `results/audits/locked_test_v1_explanations/` | Document the interpretation limits beside figures. |
| Figures and tables | Regeneration source and input artifacts | `figures/generate_method_figures.py`, locked JSON | Regenerate after final caption/style pass. |
| Environment | Pinned dependencies and execution instructions | `requirements/requirements.lock.txt`, reproducibility notebook | Test in a clean environment before deposit. |
| Reporting transparency | Claim-to-artifact table and limitations | This manuscript and Phase 11 handoffs | Re-audit after journal formatting. |

## Supplementary methodological detail

### S1. Artifact-bound execution order

The completed study is reproducible only when the data, selection and evaluation artifacts are consumed in the recorded order. First, the archive and split manifests are checked against the Phase 3 lock, including the quarantined conflicting-label records and duplicate-group assignments. Second, the loader and model-interface checks are run on identified real training images. Third, each arm is trained under its recorded seed and two-stage schedule, and its validation outputs are retained. Fourth, the validation audit applies the prespecified checkpoint and learning-rate rule and writes `configs/pretest_evaluation_freeze.json`. Only after that file is fixed is the locked test manifest evaluated. Finally, figures, tables, bootstrap contrasts and explanation panels are derived from the immutable prediction and audit artifacts.

This order matters because a result can be numerically reproducible while still being scientifically invalid if the test set influenced model selection. The companion notebook therefore reads the frozen metrics and explanation reports rather than silently retraining or recomputing a new selection. A future improvement cycle must create a new development/test lock and must not overwrite the current `results/raw/locked_test_v1` directory. The current result package is a record of one completed benchmark, not a mutable leaderboard.

### S2. Tensor and interface contract

The implementation exposes a sequence of interfaces that can be checked independently. The input loader returns a normalized RGB tensor with spatial dimensions 224Ã—224. EfficientNetB3 and ResNet50 expose 7Ã—7 spatial maps with 1536 and 2048 channels, respectively. The fusion projections produce a common 64-channel 7Ã—7 tensor. Row-major flattening changes this representation to a batch of 49 nodes with 64 features each. The fixed adjacency is a 49Ã—49 matrix with self-loops and four-neighbour grid edges; its symmetric normalization is computed from the actual degree matrix rather than from a hard-coded scalar. Graph pooling returns a 64-dimensional image vector. The quantum path maps that vector to four bounded angles, produces four expectation values, and maps them to eight logits.

The interface contract is useful for debugging because it separates representation shape errors from scientific interpretation. A valid tensor shape does not show that a node is a lesion, a valid adjacency does not show that an edge follows tissue structure, and a finite quantum gradient does not establish an advantage attributable to quantum computation. The manuscript reports these distinctions explicitly so that implementation correctness is not confused with clinical validity.

### S3. Run and selection ledger

The experiment matrix contains three initialization seeds for every arm. B1â€“B5 were evaluated at the two prespecified head learning rates, while the later graph/circuit group used the common rate selected from audited baseline validation outcomes. Each run stores its configuration, seed, selected checkpoint, validation history and prediction provenance. The selection function compares validation macro-F1 first, cross-entropy second and earlier epoch third. This deterministic tie-break rule prevents a human from choosing a visually appealing curve after observing the test results.

The frozen primary comparator is B2, the ResNet50 arm selected by the recorded validation rule. The primary contrast is B8 minus B2 macro-F1, with a prespecified absolute margin of 0.02 and 10,000 paired, class-stratified duplicate-group bootstrap draws. Secondary contrasts are interpreted only with their arm definitions and uncertainty. The ledger retains every recorded run, including lower-scoring seeds; it does not treat a high-scoring seed as a replacement for the prespecified ensemble procedure.

### S4. Metric and uncertainty interpretation

Macro-F1 is the mean of the eight class-specific F1 values and is the primary discrimination measure because the locked test allocates 150 images to every class. Accuracy is reported as a complementary image-level measure. Precision, recall and F1 are computed separately for each class from the frozen predictions. Cross-entropy uses the complete predicted probability vector, while ten-bin ECE summarizes the gap between confidence and empirical accuracy within fixed confidence bins. ECE is not a decision threshold and is not interpreted as a guarantee of calibrated confidence under a new endoscope or institution.

The paired bootstrap samples duplicate groups within class and evaluates both competing prediction vectors on the same resampled units. This preserves the paired nature of a model contrast and avoids treating two predictions on one image as independent observations. The unit limitation remains important: duplicate groups are not patients, and patient/examination identifiers are unavailable. The intervals therefore describe uncertainty conditional on this public image split and its acquisition composition. They cannot establish clinical confidence intervals or patient-level transportability.

### S5. Explanation and robustness audit details

The explanation protocol fixes the selected cases, target logit, model members, SHAP reference images and output paths before the final audit. Grad-CAM is computed through the actual prediction path to the selected class logit for both convolutional backbones. Region SHAP masks 49 nonoverlapping image regions and replaces absent regions with real training-image reference patches. The latter choice avoids synthetic noise but can still produce off-manifold coalitions, so additivity and numerical integrity are necessary but not sufficient evidence of faithfulness.

The robustness protocol uses the same original test images under prespecified lower-left masking, an equal-area lower-right control and Â±20% brightness/contrast transformations. Similar changes under the two masks cannot identify a unique overlay shortcut. The explanation audit therefore records both successful integrity checks and criterion-level results: most SHAP maps did not meet the stability threshold and one Grad-CAM map did not meet the randomization check. These outcomes are included to make the visual evidence falsifiable and to prevent the figure gallery from being mistaken for lesion ground truth.

### S6. Reproduction checklist for an independent reader

An independent reader should be able to reproduce the paper by (i) obtaining Kvasir v2 under its official terms, (ii) verifying the archive and split hashes, (iii) installing the pinned environment, (iv) running the real-image interface checks, (v) reading the recorded run configurations and frozen outputs, and (vi) executing the companion notebook. Reproducing the full training matrix may require substantial compute, but the locked tables and figures can be audited directly from the preserved JSON artifacts. Any difference in software versions, pretrained weights, simulator backend, image decoder or random-number handling must be recorded before comparing outputs.

The final release should include a machine-readable manifest with file hashes, version information, source commit, dataset terms, and a statement of which artifacts are downloadable. Checkpoints and test predictions may have distribution restrictions; the authors must state those restrictions instead of implying that a public repository exists. The same manifest should be archived with the final manuscript so that the paper, notebook and figures remain synchronized after submission.




