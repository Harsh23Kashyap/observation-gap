"""CPU-only validation of preserved evidence, without fitting or raw-pickle loading."""
from pathlib import Path
import hashlib,json,subprocess,sys
import numpy as np
P=Path(__file__).resolve().parents[1]
for name,digest in json.loads((P/'SCIENTIFIC_SEALS.json').read_text())['files'].items():assert hashlib.sha256((P/name).read_bytes()).hexdigest()==digest,name
rows=[json.loads(x) for x in (P/'analysis/results.jsonl').read_text().splitlines()];assert len(rows)==120
units={};count=0
for r in rows:
 path=P/r['result_file'];assert hashlib.sha256(path.read_bytes()).hexdigest()==r['sha256']
 with np.load(path,allow_pickle=False) as z:
  logits=z['logits'];y=z['y'][None,None];mask=z['observed'][:,None];prob=np.exp(-np.logaddexp(0,-logits));ce=np.where(logits>20,logits,np.logaddexp(0,logits))-y*logits
  metrics=np.stack([(ce*(~mask)).sum(-1)/(~mask).sum(-1),(((prob-y)**2)*(~mask)).sum(-1)/(~mask).sum(-1),(ce*mask).sum(-1)/mask.sum(-1)],axis=-1)
  assert np.allclose(metrics,z['metrics'],atol=1e-12,rtol=0);assert np.allclose(metrics.mean(2),r['means'],atol=1e-12,rtol=0);count+=int(np.prod(metrics.shape[:-1]))
  for n in np.unique(z['neuron_ids']):units.setdefault((r['kind'],r['source']+':'+str(n)),[]).append(metrics[:,:,z['neuron_ids']==n].mean(2))
summary=json.loads((P/'analysis/aggregate.json').read_text())['datasets']
for kind in ['biological','simulation']:
 values=np.stack([np.mean(v,axis=0) for k,v in sorted(units.items()) if k[0]==kind]);s=summary[kind];assert len(values)==s['equal_units'];assert np.allclose(values.mean(0),s['means'],atol=1e-12,rtol=0);delta=values[:,4,0,0]-values[:,4,1,0];assert abs(delta.mean()-s['primary_block40_masked_minus_interpolated'])<1e-12
 rng=np.random.default_rng(20261217);ci=np.quantile(delta[rng.integers(0,len(delta),(20000,len(delta)))].mean(1),[.025,.975]);assert np.allclose(ci,s['descriptive_bootstrap_95'],atol=1e-12,rtol=0)
subprocess.run([sys.executable,str(P/'scripts/check_projection.py')],check=True)
print('PASS: scientific seals,120saved prediction files,',count,'metric rows, equal-unit aggregation and descriptive intervals. No training.')
