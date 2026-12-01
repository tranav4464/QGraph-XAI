"""Write SHA-256 checksums for tracked and staged files using Git blob bytes."""
import hashlib
import subprocess
from pathlib import Path

root = Path(__file__).resolve().parent.parent.parent
names = subprocess.check_output(['git', 'ls-files', '-z'], cwd=root).decode('utf-8').split('\0')
names = sorted(n for n in names if n and n != 'RESULT_MANIFEST.sha256')
lines = []
for name in names:
    content = subprocess.check_output(['git', 'show', f':{name}'], cwd=root)
    lines.append(f'{hashlib.sha256(content).hexdigest()}  {name}\n')
(root / 'RESULT_MANIFEST.sha256').write_text(''.join(lines), encoding='utf-8', newline='\n')
print(f'Wrote {len(lines)} checksums for staged Git content.')
