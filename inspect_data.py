import json

# Check roco metadata for CUI
print("=== ROCO raw metadata ===")
with open('data/processed/roco_processed.jsonl', encoding='utf-8') as f:
    for i, line in enumerate(f):
        if i >= 3:
            break
        rec = json.loads(line)
        raw_meta = rec.get('metadata', {}).get('raw', {})
        if isinstance(raw_meta, dict):
            print('roco raw metadata keys:', list(raw_meta.keys()))
            for k, v in raw_meta.items():
                print(f'  {k}: {repr(str(v)[:200])}')
        else:
            print('roco raw metadata type:', type(raw_meta).__name__, repr(str(raw_meta)[:200]))
        print('---')

# Check mimic_cxr text sample
print("\n=== MIMIC-CXR text samples ===")
with open('data/processed/mimic_cxr_processed.jsonl', encoding='utf-8') as f:
    for i, line in enumerate(f):
        if i >= 5:
            break
        rec = json.loads(line)
        text_val = rec["text"]
        print(f"Record {i}: text = {repr(text_val[:500])}")
        print()

# Check eval_cases_final.json structure
print("=== eval_cases_final.json ===")
with open('data/eval_cases_final.json', encoding='utf-8') as f:
    data = json.load(f)
    if isinstance(data, list):
        print(f'Total cases: {len(data)}')
        print(f'First case keys: {list(data[0].keys())}')
        print(json.dumps(data[0], indent=2)[:600])
    elif isinstance(data, dict):
        print(f'Top keys: {list(data.keys())}')
        # check if there's a 'cases' key
        for k, v in data.items():
            if isinstance(v, list) and v:
                print(f'Key {k!r}: {len(v)} items, first keys: {list(v[0].keys())}')
                print(json.dumps(v[0], indent=2)[:600])
