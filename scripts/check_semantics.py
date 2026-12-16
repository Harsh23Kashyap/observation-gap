"""Structural unit/support checks only, before protocol or model scoring."""
from pathlib import Path
import json
import torch
P=Path(__file__).resolve().parents[1]
rows=[]
for path in sorted((P/'data/released/dopamine-spiking-eshel-uchida').glob('*.pt')):
 d=torch.load(path,map_location='cpu',weights_only=True);y=d['y'];r=d['raster'];a=d['a'];x=d['x']
 binned=r.reshape(r.shape[0],r.shape[1],124,25).mean(-1)
 baseline=y[:,:,:40].mean(-1,keepdim=True).clamp_min(.001);baseline=torch.logit(baseline)
 rows.append({'file':path.name,'trials':len(y),'y_min':float(y.min()),'y_max':float(y.max()),'max_raster_mean_difference':float((y-binned).abs().max()),'max_preperiod_baseline_logit_difference':float((a-baseline).abs().max()),'x_values':x.unique().tolist(),'support_counts_per_channel':x.sum(-1).unique().tolist(),'min_event_bin':int(torch.where(x!=0)[-1].min()),'max_event_bin':int(torch.where(x!=0)[-1].max()),'trial_type_values':d['type'].unique().tolist(),'finite':bool(torch.isfinite(y).all() and torch.isfinite(a).all())})
result={'scored_model_calls':0,'files':rows,'num_files':len(rows),'trials':sum(r['trials'] for r in rows),'all_fractional_spike_counts_match':all(r['max_raster_mean_difference']<1e-7 for r in rows),'all_baselines_match_first1000ms':all(r['max_preperiod_baseline_logit_difference']<1e-5 for r in rows),'support_at_most_one_event_per_channel':all(max(r['support_counts_per_channel'])<=1 for r in rows)}
(P/'DATA_SEMANTICS.json').write_text(json.dumps(result,indent=2)+'\n')
print({k:v for k,v in result.items() if k!='files'});print(rows[0])
