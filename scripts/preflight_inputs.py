"""Inspect released tensor structure with restricted loading; no model inference."""
import hashlib
import io
import json
from pathlib import Path
import zipfile
import torch

P=Path(__file__).resolve().parents[1]
rows=[]
for archive in sorted((P/'data/archives').glob('*.zip')):
    with zipfile.ZipFile(archive) as z:
        assert sum(i.file_size for i in z.infolist())<500_000_000
        assert z.testzip() is None
        for info in z.infolist():
            if info.is_dir():continue
            rel=Path(info.filename)
            assert not rel.is_absolute() and '..' not in rel.parts and (info.external_attr>>16)&0o170000!=0o120000
            body=z.read(info);target=P/'data/released'/rel;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(body)
            record={'path':str(target.relative_to(P)),'bytes':len(body),'sha256':hashlib.sha256(body).hexdigest()}
            if target.suffix=='.pt':
                try:
                    value=torch.load(io.BytesIO(body),map_location='cpu',weights_only=True)
                    record['restricted_load']='passed'
                    if isinstance(value,dict):
                        record['items']={k:({'shape':list(v.shape),'dtype':str(v.dtype)} if isinstance(v,torch.Tensor) else {'type':type(v).__name__}) for k,v in value.items()}
                    else:record['type']=type(value).__name__
                except Exception as exc:record['restricted_load']='failed';record['error']=str(exc)
            rows.append(record)
result={'torch':torch.__version__,'cpu_only':True,'scored_models_or_policy_calls':0,'files':rows,'unsafe_pickle_fallback_used':False}
(P/'DATA_PREFLIGHT.json').write_text(json.dumps(result,indent=2)+'\n')
print('Files',len(rows),'PTrestrictedpassed',sum(r.get('restricted_load')=='passed' for r in rows),'failed',sum(r.get('restricted_load')=='failed' for r in rows))
for row in rows[:2]:print(json.dumps(row,indent=2))
