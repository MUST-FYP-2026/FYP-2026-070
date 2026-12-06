from pathlib import Path
import hashlib
import json

root=Path(__file__).resolve().parent
manifest=json.loads((root/'manifest.json').read_text(encoding='utf-8'))
errors=[]
for path,want in manifest['files'].items():
    file=root/path
    if not file.is_file(): errors.append(f'missing: {path}')
    elif hashlib.sha256(file.read_bytes()).hexdigest()!=want: errors.append(f'changed: {path}')
print(f'Checked {len(manifest["files"])} files.')
if errors:
    print('\n'.join(errors))
    raise SystemExit(1)
print('PASS: every packaged file matches the manifest.')
