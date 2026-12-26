"""Build an output-free research notebook from the checked project modules."""

from pathlib import Path

import nbformat as nbf


def main() -> None:
    cells = [
        nbf.v4.new_markdown_cell(
            "# QGraph-XAI: reproducible Kvasir v2 experiments\n\n"
            "**Task:** eight-class GI endoscopic image classification. The assigned abstract's "
            "98.2% accuracy, 97.8% F1 and 4.5% gain are unverified. This notebook reads the "
            "locked project artifacts; it does not download data, train full models, or open "
            "test images before the pretest freeze. Run from the `QGraph-XAI` project root.\n\n"
            "All implementation and gradient checks use identified real Kvasir training images. "
            "Long training commands remain in the phase reports and source scripts."
        ),
        nbf.v4.new_code_cell(
            "from pathlib import Path\n"
            "import json, sys, hashlib\n"
            "import numpy as np, pandas as pd, torch, torchvision\n"
            "from IPython.display import display, Image\n"
            "from verify_data_split import verify\n"
            "from build_duplicate_aware_split import read_csv, CLASSES\n"
            "from qgraph_xai.data import KvasirZipDataset\n"
            "from qgraph_xai.models import QGraphModel, grid_adjacency\n"
            "ROOT = Path.cwd()\n"
            "assert (ROOT / 'data/phase3/split_lock.json').exists(), 'Run from the project root'\n"
            "print('Python:', sys.version.split()[0], 'PyTorch:', torch.__version__, 'torchvision:', torchvision.__version__)\n"
            "cuda_available = torch.cuda.is_available() and torch.cuda.device_count() > 0\n"
            "print('CUDA:', cuda_available, torch.cuda.get_device_name(0) if cuda_available else 'CPU')"
        ),
        nbf.v4.new_markdown_cell("## Locked dataset and class balance\n\nThe verifier checks manifest hashes, eligibility, duplicate groups and class counts. It does not inspect test image content or use test scores."),
        nbf.v4.new_code_cell(
            "verify(ROOT / 'data/phase3', lock=False)\n"
            "manifests = {split: read_csv(ROOT / f'data/phase3/{split}_manifest.csv') for split in ('train','val','test')}\n"
            "counts = pd.DataFrame({split: pd.Series([row['label'] for row in rows]).value_counts() for split, rows in manifests.items()}).reindex(CLASSES)\n"
            "display(counts)\n"
            "lock = json.loads((ROOT / 'data/phase3/split_lock.json').read_text(encoding='utf-8'))\n"
            "print('Official archive SHA-256 recorded at acquisition:', lock['archive_sha256'])"
        ),
        nbf.v4.new_markdown_cell("## Shortcut audit after the actual model input crop\n\nThe fixed green-pixel screen is an overlay *proxy*. Green tissue can trigger it, and prevalence alone does not prove classifier reliance."),
        nbf.v4.new_code_cell(
            "audit_path = ROOT / 'results/raw/phase4_model_input_green_audit.json'\n"
            "if audit_path.exists():\n"
            "    audit = json.loads(audit_path.read_text(encoding='utf-8'))\n"
            "    green = pd.DataFrame({split: {name: entry['fraction'] for name, entry in counts.items()} for split, counts in audit['splits'].items()}).reindex(CLASSES)\n"
            "    display(green.style.format('{:.1%}'))\n"
            "else:\n"
            "    print('Model-input artifact audit pending; run audit_model_input_artifacts.py on train/val.')"
        ),
        nbf.v4.new_markdown_cell("## Exact implemented architecture\n\nBoth pretrained CNNs yield 7Ã—7 spatial maps. The fused map becomes 49 row-major feature-region nodes, followed by two residual GCN blocks. The four-qubit head uses analytic expectation values. The one-image path below uses a **real training image** and makes no accuracy claim."),
        nbf.v4.new_code_cell(
            "adj = grid_adjacency(7)\n"
            "assert adj.shape == (49,49) and torch.count_nonzero(adj).item() == 217\n"
            "image, label, image_id = KvasirZipDataset('train', check_lock=False)[0]\n"
            "device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')\n"
            "model = QGraphModel('B8', pretrained=True).to(device).eval()\n"
            "with torch.no_grad():\n"
            "    maps = model.feature_maps(image.unsqueeze(0).to(device))\n"
            "    logits = model(image.unsqueeze(0).to(device))\n"
            "print({'split':'train','image_id':image_id,'input':tuple(image.shape),'B3_map':tuple(maps[0].shape),'ResNet_map':tuple(maps[1].shape),'adjacency':tuple(adj.shape),'logits':tuple(logits.shape)})\n"
            "del model"
        ),
        nbf.v4.new_code_cell(
            "display(Image(filename=str(ROOT / 'figures/graph_construction.png'), width=850))\n"
            "display(Image(filename=str(ROOT / 'figures/four_qubit_circuit.png'), width=1000))"
        ),
        nbf.v4.new_markdown_cell("## Explanation reliability is an experiment\n\nGrad-CAM must trace the final class logit through both CNN paths. The 7Ã—7 permutation-Shapley estimator uses fixed real training references, but masked image hybrids may be off distribution. Its untrained-head pilot measures mechanics and variance only; trained-model sanity checks remain pending."),
        nbf.v4.new_code_cell(
            "for budget in (250, 2000):\n"
            "    name = 'phase8_shap_order_stability_real_train_pilot.json' if budget == 250 else 'phase8_shap_order_stability_2000_real_train_pilot.json'\n"
            "    path = ROOT / 'runs' / name\n"
            "    if path.exists():\n"
            "        record = json.loads(path.read_text(encoding='utf-8'))\n"
            "        print({'untrained_head_budget':budget, 'spearman':record['spearman_49_region_values'], 'top10_overlap':record['top_10_absolute_region_overlap']})"
        ),
        nbf.v4.new_markdown_cell("## Development results and missing-run audit\n\nPilot and interim validation numbers are not locked-test findings. The full result tables, paired intervals, robustness contrasts and trained-model explanations will be regenerated here only after the prespecified runs and pretest freeze exist."),
        nbf.v4.new_code_cell(
            "from run_training_matrix import ARMS, SEEDS, candidate_lrs_for_arm, run_dir\n"
            "status = []\n"
            "for arm in ARMS:\n"
            "    rates = candidate_lrs_for_arm(arm)\n"
            "    completed = sum((run_dir(arm,seed,lr) / 'complete.json').exists() for seed in SEEDS for lr in rates)\n"
            "    common_pending = arm in {'B6','B7','B8','A1','A2','A3','A5'} and not (ROOT / 'results/raw/phase7_common_lr_selection.json').exists()\n"
            "    planned = len(SEEDS) if common_pending else len(SEEDS)*len(rates)\n"
            "    status.append({'arm':arm,'completed_runs':completed,'planned_runs':planned,'planned_learning_rates':'one common rate pending' if common_pending else rates})\n"
            "assert sum(row['planned_runs'] for row in status) == 51, 'Run schedule differs from the committed 51-run amendment'\n"
            "display(pd.DataFrame(status))\n"
            "print('Pretest freeze:', (ROOT / 'pretest_evaluation_freeze.json').exists())\n"
            "print('Locked-test metrics:', (ROOT / 'results/derived/locked_test_v1_metrics.json').exists())"
        ),
        nbf.v4.new_markdown_cell(
            "## Recompute completed validation-run integrity and metrics\n\n"
            "This reads only saved predictions for real locked validation images. "
            "The table updates as the full matrix finishes; it is not a test-score table."
        ),
        nbf.v4.new_code_cell(
            "from audit_completed_validation_runs import audit_run, read_csv as read_locked_csv\n"
            "val_manifest = read_locked_csv(ROOT / 'data/phase3/val_manifest.csv')\n"
            "class_index = {name: i for i, name in enumerate(CLASSES)}\n"
            "complete_dirs = sorted(path.parent for path in (ROOT / 'runs').glob('phase*/**/complete.json') if not any(part.endswith('_pilots') for part in path.parts))\n"
            "validation_audits = [audit_run(path, val_manifest, class_index) for path in complete_dirs]\n"
            "display(pd.DataFrame(validation_audits).sort_values('run') if validation_audits else pd.DataFrame({'status':['No full-budget run complete']}))"
        ),
        nbf.v4.new_markdown_cell(
            "## Validation-only view diagnostic\n\n"
            "The geometric crop audit measures frame coverage, not lesion loss. "
            "The optional full-frame screen averages two views of the same real validation images. "
            "It is exploratory until the same-device repeat and all-arm comparison support a common frozen rule."
        ),
        nbf.v4.new_code_cell(
            "crop_path = ROOT / 'runs/validation_crop_geometry.json'\n"
            "if crop_path.exists():\n"
            "    crop = json.loads(crop_path.read_text(encoding='utf-8'))\n"
            "    assert crop['validation_manifest_sha256'] == hashlib.sha256((ROOT / 'data/phase3/val_manifest.csv').read_bytes()).hexdigest()\n"
            "    print('Median original-frame area visible to centre crop:', round(crop['all_images']['median'], 4))\n"
            "for screen_name in ('full_frame', 'original_same_device_full_frame'):\n"
            "    screen_dir = ROOT / 'runs/validation_screens/B1_seed11_lr1e-04' / screen_name\n"
            "    report_path, audit_path = screen_dir / 'screen_metrics.json', screen_dir / 'independent_audit.json'\n"
            "    if report_path.exists() and audit_path.exists():\n"
            "        view_report = json.loads(report_path.read_text(encoding='utf-8'))\n"
            "        view_audit = json.loads(audit_path.read_text(encoding='utf-8'))\n"
            "        assert view_audit['status'] == 'pass' and view_report['run'] == view_audit['run']\n"
            "        print(screen_name, {name: round(rec['macro_f1'], 4) for name, rec in view_report['edits'].items()})\n"
            "all_arm_view_path = ROOT / 'runs/validation_view_matrix/all_arm_report.json'\n"
            "if all_arm_view_path.exists():\n"
            "    all_arm_view = json.loads(all_arm_view_path.read_text(encoding='utf-8'))\n"
            "    plan_path = ROOT / 'runs/validation_view_matrix/selection_plan.json'\n"
            "    assert all_arm_view['status'] == 'complete' and all_arm_view['selection_plan_sha256'] == hashlib.sha256(plan_path.read_bytes()).hexdigest()\n"
            "    display(pd.DataFrame([{'arm': arm, 'original_macro_f1': rec['original']['macro_f1'], 'two_view_macro_f1': rec['equal_weight_blend']['macro_f1'], 'delta': rec['blend_minus_original_macro_f1']} for arm, rec in all_arm_view['arm_metrics'].items()]).sort_values('arm'))\n"
            "print('These are validation diagnostics, not test results.')"
        ),
        nbf.v4.new_markdown_cell(
            "## Frozen test tables and robustness, when available\n\n"
            "The next cell is inert until the pretest freeze and one-time locked evaluation exist. "
            "It verifies the freeze and rebuilds summary tables from the saved metric artifact; "
            "it does not rerun inference or select a model from test scores."
        ),
        nbf.v4.new_code_cell(
            "freeze_path = ROOT / 'pretest_evaluation_freeze.json'\n"
            "metrics_path = ROOT / 'results/derived/locked_test_v1_metrics.json'\n"
            "if freeze_path.exists() and metrics_path.exists():\n"
            "    from evaluate_locked_test import preflight\n"
            "    frozen, freeze_sha = preflight()\n"
            "    final = json.loads(metrics_path.read_text(encoding='utf-8'))\n"
            "    assert final['pretest_freeze_sha256'] == freeze_sha\n"
            "    display(pd.DataFrame([{'arm': arm, 'macro_f1': rec['macro_f1'], 'accuracy': rec['accuracy'], 'cross_entropy': rec['cross_entropy'], 'ece_10_bins': rec['ece_10_bins']} for arm, rec in final['arm_metrics'].items()]).sort_values('arm'))\n"
            "    display(pd.DataFrame([{'contrast': name, 'difference': rec['observed_difference'], 'ci_low': rec['confidence_interval_95_percentile'][0], 'ci_high': rec['confidence_interval_95_percentile'][1]} for name, rec in final['paired_contrasts'].items()]))\n"
            "    display(pd.DataFrame([{'edit': edit, 'B8_macro_f1': by_arm['B8']['macro_f1'], 'B8_delta': by_arm['B8']['delta_macro_f1_from_original']} for edit, by_arm in final['robustness_arm_metrics'].items()]))\n"
            "else:\n"
            "    print('Frozen test tables pending; no test images or metrics opened.')"
        ),
        nbf.v4.new_markdown_cell(
            "## Frozen B8 attribution checks, when available\n\n"
            "The next cell reads only saved 7Ã—7 attribution arrays after the frozen metrics and "
            "deterministic case selection exist. The displayed case is the first case in the "
            "predeclared order, not a hand-picked heatmap. SHAP masked-image hybrids may be off distribution; "
            "these maps are model-behavior diagnostics, not validated lesion boundaries."
        ),
        nbf.v4.new_code_cell(
            "explanation_path = ROOT / 'results/audits/locked_test_v1_explanations/report.json'\n"
            "explanation_audit_path = ROOT / 'results/audits/locked_test_v1_explanations/independent_audit.json'\n"
            "if freeze_path.exists() and metrics_path.exists() and explanation_path.exists() and explanation_audit_path.exists():\n"
            "    import matplotlib.pyplot as plt\n"
            "    explanation_report = json.loads(explanation_path.read_text(encoding='utf-8'))\n"
            "    explanation_audit = json.loads(explanation_audit_path.read_text(encoding='utf-8'))\n"
            "    assert explanation_audit['status'] == 'pass' and explanation_audit['report_sha256'] == hashlib.sha256(explanation_path.read_bytes()).hexdigest()\n"
            "    started_path = ROOT / 'results/derived/locked_test_v1_started.json'\n"
            "    assert explanation_report['status'] == 'complete' and explanation_report['started_sha256'] == hashlib.sha256(started_path.read_bytes()).hexdigest()\n"
            "    display(pd.DataFrame([{'seed': r['seed'], 'target_class': r['target_class'], 'shap_spearman': r['shap_spearman'], 'shap_top10_overlap': r['shap_top10_overlap'], 'shap_deletion_drop': r['shap_top_minus_bottom_drop']} for r in explanation_report['per_target']]).describe(include='all'))\n"
            "    first = explanation_report['per_target'][0]\n"
            "    artifact_path = ROOT / first['artifact']\n"
            "    assert hashlib.sha256(artifact_path.read_bytes()).hexdigest() == first['artifact_sha256']\n"
            "    artifact = json.loads(artifact_path.read_text(encoding='utf-8'))\n"
            "    maps = [np.asarray(artifact['grad_cam'][name]['regions_7x7']) for name in ('efficientnet_b3','resnet50')] + [np.asarray(artifact['shap']['first']['values_7x7'])]\n"
            "    fig, axes = plt.subplots(1, 3, figsize=(9, 3))\n"
            "    for axis, values, title in zip(axes, maps, ('EfficientNetB3 Grad-CAM','ResNet50 Grad-CAM','Input-region SHAP')):\n"
            "        axis.imshow(values, cmap='coolwarm'); axis.set_title(title); axis.set_xticks([]); axis.set_yticks([])\n"
            "    plt.tight_layout(); display(fig); plt.close(fig)\n"
            "else:\n"
            "    print('Frozen trained-B8 attribution report and independent audit pending; no test image or heatmap opened.')"
        ),
        nbf.v4.new_markdown_cell(
            "## Reproduction and interpretation boundary\n\n"
            "Use `run_training_matrix.py` for the 12-arm Ã— 3-seed Ã— 2-LR train/validation matrix. "
            "The matrix is compute intensive on a 6 GB RTX 4050; the runner saves restart state "
            "and refuses to overwrite incomplete runs. `../scripts/freeze_validation_selection.py` is the "
            "validation-only gate. Locked-test evaluation and explanations require its immutable "
            "selection artifact. No patient identifiers exist, so the split and duplicate-group "
            "bootstrap cannot establish patient-level generalization. Do not treat the simulated "
            "four-qubit circuit as evidence of quantum speedup."
        ),
    ]
    for index, cell in enumerate(cells):
        cell.id = f"qgraph-xai-{index:02d}"

    notebook = nbf.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"display_name": "QGraph-XAI (venv)", "language": "python", "name": "qgraph-xai"},
        "language_info": {"name": "python", "version": "3.10"},
    })
    output = Path("notebooks/qgraph_xai_reproducibility.ipynb")
    nbf.write(notebook, output)
    print(f"Wrote {output} with {len(cells)} output-free cells")


if __name__ == "__main__":
    main()


