"""Registered equal-source aggregation of preserved predictions; no fitting."""
from pathlib import Path
import json
import numpy as np
root=Path(__file__).resolve().parents[1]
records=[json.loads(x) for x in (root/'analysis/results.jsonl').read_text().splitlines()]
assert json.loads((root/'analysis/independent-check.json').read_text())['passed']
report={'aggregation':'Within-neuron trial means, then three seed means, then equal neuron/file means. Descriptive file bootstrap; animal independence not established.','datasets':{}}
for kind in ['biological','simulation']:
    grouped={}
    for r in records:
        if r['kind']!=kind:continue
        with np.load(root/r['result_file'],allow_pickle=False) as z:
            for neuron in np.unique(z['neuron_ids']):
                key=r['source']+':'+str(neuron)
                grouped.setdefault(key,[]).append(z['metrics'][:,:,z['neuron_ids']==neuron,:].mean(axis=2))
    assert all(len(v)==3 for v in grouped.values())
    values=np.stack([np.mean(v,axis=0) for k,v in sorted(grouped.items())])
    delta=values[:,4,0,0]-values[:,4,1,0]
    rng=np.random.default_rng(20261217)
    boot=delta[rng.integers(0,len(delta),(20000,len(delta)))].mean(axis=1)
    report['datasets'][kind]={'equal_units':len(values),'conditions':records[0]['conditions'],'policies':records[0]['policies'],'metrics':records[0]['metrics_order'],'means':values.mean(axis=0).tolist(),'primary_block40_masked_minus_interpolated':float(delta.mean()),'descriptive_bootstrap_95':np.quantile(boot,[.025,.975]).tolist(),'masked_wins':int((delta < -1e-12).sum()),'ties':int((np.abs(delta)<=1e-12).sum()),'masked_losses':int((delta>1e-12).sum()),'per_unit_primary':dict(zip(sorted(grouped),delta.tolist()))}
(root/'analysis/aggregate.json').write_text(json.dumps(report,indent=2)+'\n')
for k,v in report['datasets'].items():print(k,{x:v[x] for x in ['equal_units','primary_block40_masked_minus_interpolated','descriptive_bootstrap_95','masked_wins','ties','masked_losses']})
