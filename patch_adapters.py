from pathlib import Path

files = list(Path('src/adapters').glob('*_adapter.py'))
repls = {
    'raw.get("text", "").strip()': '(raw.get("text") or "").strip()',
    'raw.get("question", "").strip()': '(raw.get("question") or "").strip()',
    'raw.get("answer", "").strip()': '(raw.get("answer") or "").strip()',
}

for p in files:
    s = p.read_text(encoding='utf-8')
    orig = s
    for a, b in repls.items():
        s = s.replace(a, b)
    if s != orig:
        p.write_text(s, encoding='utf-8')
        print('patched', p)
