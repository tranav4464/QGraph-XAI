"""Check frozen ensemble predictions against the recorded locked-test metrics."""
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
run = ROOT / 'results' / 'raw' / 'locked_test_v1'
record = json.loads((ROOT / 'results' / 'derived' / 'locked_test_v1_metrics.json').read_text(encoding='utf-8'))
manifest = list(csv.DictReader((ROOT / 'data' / 'phase3' / 'test_manifest.csv').open(encoding='utf-8', newline='')))
classes = record['classes']
expected = {r['image_id']: classes.index(r['label']) for r in manifest}
assert len(expected) == len(manifest) == record['image_count'], 'Test manifest has duplicate or missing IDs'
for arm, saved in record['arm_metrics'].items():
    path = run / f'{arm}_ensemble_predictions.csv'
    rows = list(csv.DictReader(path.open(encoding='utf-8', newline='')))
    seen = set()
    matrix = [[0] * len(classes) for _ in classes]
    for row in rows:
        key = row['image_id']; label = int(row['label']); pred = int(row['prediction'])
        assert key not in seen and key in expected and label == expected[key], f'{arm}: inconsistent image {key}'
        seen.add(key)
        probs = [float(row[f'p{i}']) for i in range(len(classes))]
        assert all(math.isfinite(p) and 0 <= p <= 1 for p in probs), f'{arm}: invalid probability'
        assert abs(sum(probs) - 1) < 1e-5 and pred == max(range(len(probs)), key=probs.__getitem__), f'{arm}: invalid prediction'
        matrix[label][pred] += 1
    assert seen == expected.keys(), f'{arm}: incomplete test set'
    accuracy = sum(matrix[i][i] for i in range(len(classes))) / len(rows)
    f1 = []
    for i in range(len(classes)):
        tp = matrix[i][i]; denom = sum(matrix[i]) + sum(row[i] for row in matrix)
        f1.append(2 * tp / denom if denom else 0.0)
    macro = sum(f1) / len(f1)
    assert matrix == saved['confusion_matrix'], f'{arm}: confusion matrix mismatch'
    assert abs(accuracy - saved['accuracy']) < 1e-10 and abs(macro - saved['macro_f1']) < 1e-10, f'{arm}: metric mismatch'
    print(f'{arm}: n={len(rows)} accuracy={accuracy:.4%} macro-F1={macro:.4%} verified')
print(f'Verified {len(record["arm_metrics"])} arms against frozen predictions and test manifest.')


