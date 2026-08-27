import json, sys
sys.path.insert(0, '.')
from scripts.run_m2_bm25_eval import gold_id_to_corpus_id

# Load eval cases
with open('data/eval_cases_final.json', encoding='utf-8') as f:
    cases = json.load(f)

# Check mimic_cxr
mimic_cases = [c for c in cases if c.get('dataset') == 'mimic_cxr' and c.get('gold_text_id')]
print(f'mimic_cxr eval cases with gold_text_id: {len(mimic_cases)}')
for c in mimic_cases[:3]:
    gid = c['gold_text_id']
    cid = gold_id_to_corpus_id(gid)
    print(f'  gold: {gid}')
    print(f'  -> corpus: {cid}')

# Load corpus meta
with open('pipeline_output/indexes/bm25_meta.jsonl', encoding='utf-8') as f:
    meta = [json.loads(l) for l in f]

meta_ids = set(m.get('parent_global_id', '') for m in meta)

print()
print('Checking if corpus IDs exist:')
for c in mimic_cases[:3]:
    gid = c['gold_text_id']
    cid = gold_id_to_corpus_id(gid)
    found = cid in meta_ids
    print(f'  {cid} -> FOUND: {found}')

# Show some actual mimic_cxr corpus IDs
mimic_ids = [m for m in meta_ids if m.startswith('mimic_cxr')][:5]
print()
print('Sample mimic_cxr corpus IDs:')
for mid in mimic_ids:
    print(f'  {mid}')

# Check bioasq too
bioasq_cases = [c for c in cases if c.get('dataset') == 'bioasq' and c.get('gold_text_id')]
print()
print(f'bioasq eval cases: {len(bioasq_cases)}')
for c in bioasq_cases[:3]:
    gid = c['gold_text_id']
    cid = gold_id_to_corpus_id(gid)
    found = cid in meta_ids
    print(f'  gold: {gid} -> corpus: {cid} -> FOUND: {found}')

bioasq_ids = [m for m in meta_ids if m.startswith('bioasq')][:5]
print()
print('Sample bioasq corpus IDs:')
for bid in bioasq_ids:
    print(f'  {bid}')
