"""Freeze trial splits and synthetic observation masks before model scoring."""
from pathlib import Path
import hashlib,json
import numpy as np
import torch
P=Path(__file__).resolve().parents[1]
rows=[]
files=sorted((P/'data/released/dopamine-spiking-eshel-uchida').glob('*.pt'))+sorted((P/'data/released/dopamine-spiking-simulated').glob('*.pt'))
for path in files:
    d=torch.load(path,map_location='cpu',weights_only=True);n=len(d['y']);identity=path.relative_to(P).as_posix()
    order=sorted(range(n),key=lambda i:hashlib.sha256(f'split-v1|{identity}|{i}'.encode()).digest())
    a=int(.6*n);b=int(.8*n)
    row={'path':identity,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'train':order[:a],'validation':order[a:b],'test':order[b:],'neurons':d['y'].shape[1],'test_masks':{}}
    for trial in row['test']:
        masks={}
        for shape in ['iid','block']:
            for fraction in [.2,.4,.6]:
                key=f'{shape}_{int(100*fraction)}';seed=int.from_bytes(hashlib.sha256(f'mask-v1|{identity}|{trial}|{key}'.encode()).digest()[:8],'little');rng=np.random.default_rng(seed);count=round(84*fraction)
                if shape=='iid':hidden=sorted(rng.choice(np.arange(40,124),count,replace=False).tolist())
                else:
                    start=int(rng.integers(40,125-count));hidden=list(range(start,start+count))
                masks[key]=hidden
        row['test_masks'][str(trial)]=masks
    rows.append(row)
result={'split_rule':'per-source-file hash ordering,60/20/20; simulation trial split shared across all40neurons','mask_rule':'only bins40..123 may be removed; first40baseline bins always observed; one fixed mask per source/trial/condition,shared across seeds/policies','conditions':['iid_20','iid_40','iid_60','block_20','block_40','block_60'],'files':rows,'model_initialization_seeds':[20261217,20261218,20261219]}
(P/'COHORT.json').write_text(json.dumps(result,indent=2)+'\n');print('Sources',len(rows),'test realtrials',sum(len(r['test']) for r in rows if r['neurons']==1),'testsimtrials',sum(len(r['test']) for r in rows if r['neurons']==40))
