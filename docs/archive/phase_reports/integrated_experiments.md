# Phase 7: Integrated QGraph-XAI experiments

**Status:** Queued behind the active Phase 4 B1â€“B5 matrix. No Phase 7 arm has started, no graph or quantum performance benefit is established, and the locked test remains untouched. Runtime/scope amendment: Phase 4 retains 30 baseline runs; Phase 7 will use one shared learning rate selected from those baselines, reducing its seven arms to 21 runs (three seeds each). A5 remains a secondary control.

**Controlling inputs:** [Phase 0 abstract specification](phase_0_abstract_implementation_specification.md), [Phase 2 gap/evaluation protocol](phase_2_gap_and_feasibility_analysis.md), [Phase 3 locked split](phase_3_dataset_data_integrity_report.md), [Phase 4 baselines](phase_4_baseline_experiment_report.md), [Phase 5 graph implementation](phase_5_graph_gnn_design_report.md), [Phase 6 circuit implementation](phase_6_qnn_design_verification_report.md).

## Abstract-centred question

The assigned architecture is EfficientNetB3 **and** ResNet50 spatial fusion â†’ 49 feature-region nodes on a fixed 7Ã—7 grid â†’ two residual GCN layers â†’ four-angle encoding â†’ a simulated four-qubit, two-layer entangling variational circuit â†’ eight class logits. Phase 7 asks whether the GNN and circuit improve the locked Kvasir v2 **eight-class GI** task after strong spatial and classical controls. The original abstract's 98.2% accuracy, 97.8% F1 and 4.5% improvement remain unverified. Nodes are not annotated lesions; a simulated circuit cannot establish quantum speedup.

## Required arms and direct contrasts

| Arm | Model difference | Primary interpretation |
|---|---|---|
| B6 | Dual CNN fusion, 49-node grid and GCN, standard classifier | Graph versus B3 pooling, B4 spatial convolution and B5 node MLP |
| B7 | B6 with four-dimensional classical tanh bottleneck | Near-parameter-matched control for B8 |
| B8 | B6 with four-angle/four-qubit circuit and 4â†’8 output layer | Full assigned pipeline |
| A1 | B8 with self-loops only | Dependence on neighbor edges |
| A2 | B8 without CNOT gates | Dependence on entanglement pattern |
| A3 | B8 with one variational layer | Dependence on second circuit layer |
| A5 | B6 with parameter-equal four-dimensional sine head | Secondary classical nonlinear control |

B5 and B6 have equal measured parameter counts. B7 has four more trainable parameters than B8; A5 has exactly equal measured head and total parameter counts. These equalities do not imply identical function classes or optimization difficulty. Interpret direct differences with seed variation and compute cost.

## Execution and integrity gate

The [matrix runner](../../../scripts/run_training_matrix.py) uses seeds `11,23,47`, the same two training stages, physical/effective batch 4/16, checkpoint rule and validation-only selection. Phase 4 runs B1â€“B5 at both `1e-4` and `3e-4` (30 runs). After all 30 finish and pass per-image validation audits, the queue selects one common Phase 7 learning rate using the documented unweighted mean of selected B1â€“B5 validation macro-F1 values, then runs B6/B7/B8 and A1/A2/A3/A5 at that rate (21 runs). Phase 4 uses zero data-loader workers; Phase 7 is amended to use two, retaining the same batch sizes and disclosing the augmentation-timing difference. Each run verifies the split lock before loading train/validation images. The live Phase 7 queue (PID **30588**) is waiting for the Phase 4 matrix (PID **13612**); it will also audit the 30 Phase 4 predictions and guarded legacy logits export before choosing the rate. The process IDs are session-specific; the command and protocol are the reproducibility identifiers. See the [runtime amendment](../../../docs/reproducibility_notes.md).

Each integrated run must save its exact config, epoch history, selected checkpoint, ordered 1,200-image validation logits/probabilities, selected macro-F1/cross-entropy, duration and CUDA allocation. Failed or interrupted runs remain visible; a compatible `last_state.pt` allows deterministic resume under the same config. [The completed-run audit](audit_completed_validation_runs.py) will recheck selected predictions against the locked validation manifest and metrics. No test image is loaded by these commands.

## Implementation evidence already available

- Real Kvasir **training-image** checks passed batch-four forward/backward for B8 and A1/A2/A3, with nonzero finite gradients through both CNN spatial maps and circuit parameters.
- The analytic circuit repeated exactly on four train-image-derived angle vectors. A short B8 real-image integration pilot passed Stage Aâ†’B after FP32 circuit isolation and bypassing a no-op adaptive pool. Those pilots are mechanics checks, not accuracy estimates.
- B7 and A5 classical heads passed real-image gradient checks. The 32-image B8 pilot and train-only SHAP/Grad-CAM mechanics records do not establish comparative accuracy or clinically meaningful localization.

## Results table to populate from artifacts

| Arm | Completed seeds Ã— rates | Validation-selected rate | Three-seed validation macro-F1 | Selected wall time / peak memory | Failure or deviation |
|---|---:|---:|---:|---:|---|
| B6 | 0/3 | Pending | Pending | Pending | None observed |
| B7 | 0/3 | Pending | Pending | Pending | None observed |
| B8 | 0/3 | Pending | Pending | Pending | None observed |
| A1 | 0/3 | Pending | Pending | Pending | None observed |
| A2 | 0/3 | Pending | Pending | Pending | None observed |
| A3 | 0/3 | Pending | Pending | Pending | None observed |
| A5 | 0/3 | Pending | Pending | Pending | None observed |

The final table must be regenerated from run files, not manually selected favorable epochs. The validation-best nonquantum B1â€“B7 comparator, selected rate per arm and absolute macro-F1 margin 0.02 will be frozen by [../scripts/freeze_validation_selection.py](../scripts/freeze_validation_selection.py) after all 48 required runs finish: 30 Phase 4 runs plus 18 Phase 7 runs across B6/B7/B8/A1/A2/A3. A5 enters if all three optional common-rate runs finish. The locked-test contrasts will then be executed once by [evaluate_locked_test.py](evaluate_locked_test.py).

## Gate decision and next handoff

**HOLD:** The Phase 4 prerequisite has not yet completed. After the 30-run baseline gate, complete the 18 required integrated runs and the three A5 runs if executable, audit every run, quantify graph and circuit increments against direct controls on validation without test-based decisions, update this report with results and failure records, then prepare the [Phase 8 freeze](phase_8_evaluation_explainability_report.md). Do not rewrite the assigned abstract's performance numbers until the frozen test metrics exist.



