"""Check every public trial block against preserved full-cohort arrays."""
from pathlib import Path
import json,hashlib
import numpy as np
P=Path(__file__).resolve().parents[1]
index=json.loads((P/'site/data.json').read_text());assert hashlib.sha256((P/'site/data.json').read_bytes()).hexdigest()==(P/'site/data.sha256').read_text().strip()
rows=[json.loads(x) for x in (P/'analysis/results.jsonl').read_text().splitlines()];by_hash={r['sha256']:r for r in rows};cohort={r['path']:r for r in json.loads((P/'COHORT.json').read_text())['files']};loaded={};seen=set()
for m in index['cases']:
 p=P/'site'/m['file'];assert hashlib.sha256(p.read_bytes()).hexdigest()==m['sha256'];d=json.loads(p.read_text());r=by_hash[d['result_sha256']];path=P/r['result_file'];assert hashlib.sha256(path.read_bytes()).hexdigest()==r['sha256']
 if str(path) not in loaded:loaded[str(path)]=np.load(path,allow_pickle=False)
 z=loaded[str(path)];ids=np.flatnonzero((z['test_trial_ids']==d['trial'])&(z['neuron_ids']==d['neuron']));assert len(ids)==1;i=int(ids[0]);assert d['trial'] in cohort[r['source']]['test'][:2]
 for key,value in [('y',z['y'][i]),('logits',z['logits'][:,:,i]),('metrics',z['metrics'][:,:,i]),('observed_singular_values',z['singular_values'][:,i])]:assert np.allclose(d[key],value,atol=5.1e-11,rtol=0),(d['id'],key)
 assert np.array_equal(d['observed'],z['observed'][:,i]);assert d['input_sha256']==r['input_sha256'];assert d['seed']==r['seed'];assert d['kind']==r['kind'];seen.add((d['result_sha256'],i))
 if d['coefficients'] is not None:assert np.allclose(np.einsum('tk,cpk->cpt',d['design'],d['coefficients'])+d['baseline'],d['logits'],atol=2e-7,rtol=0)
assert len(seen)==474
assert index['aggregate']==json.loads((P/'analysis/aggregate.json').read_text())
print('PASS: all474case inputs, logits, metrics, masks, source/result hashes, deterministic inclusion and reconstructed contributions; exact aggregate projection.')
