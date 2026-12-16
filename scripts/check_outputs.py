"""Independent NumPy reconstruction of saved inputs, metrics and selected inference.

No collector or dense-model imports. Tensor decoding uses restricted Torch
loading only; all reconstruction and reference inference below use NumPy.
"""
from pathlib import Path
import hashlib,json
import numpy as np
import torch
P=Path(__file__).resolve().parents[1]

def sigmoid(z):return np.exp(-np.logaddexp(0,-z))
def matrix_for(h,support):
    result=np.zeros((124,3))
    for k in range(3):
        positions=np.flatnonzero(support[k]);assert len(positions)<=1
        if len(positions):
            start=int(positions[0]);stop=min(124,start+24);result[start:stop,k]=h[k,:stop-start]
    return result

def reference(matrix,y,base,observed,policy):
    original=y.copy()
    if policy=='zero100':y=np.where(observed,y,0)
    elif policy=='baseline100':y=np.where(observed,y,sigmoid(base))
    elif policy=='interpolate100':y=np.interp(np.arange(124),np.flatnonzero(observed),y[observed])
    mask=observed.astype(float) if policy.startswith('masked') else np.ones(124)
    if policy=='full100':y=original
    previous=np.zeros(3);extrapolated=previous.copy();momentum=np.array([1.],dtype=np.float32)
    for _ in range(1000 if policy=='masked1000' else 100):
        gradient=matrix.T@(mask*(sigmoid(matrix@extrapolated+base)-y))
        current=extrapolated-.1*gradient
        next_momentum=(np.float32(1)+np.sqrt(np.float32(1)+np.float32(4)*momentum*momentum))/np.float32(2)
        extrapolated=current+(momentum-1)/next_momentum*(current-previous)
        previous=current;momentum=next_momentum
    return matrix@previous+base

if __name__=='__main__':
    complete=json.loads((P/'analysis/COMPLETE.json').read_text());assert complete['terminal']
    rows=[json.loads(l) for l in (P/'analysis/results.jsonl').read_text().splitlines()];assert len(rows)==120
    sources={r['path']:r for r in json.loads((P/'COHORT.json').read_text())['files']};loaded={};comparisons=0;max_error=0.;metric_rows=0
    for row in rows:
        source=sources[row['source']];path=P/source['path'];assert hashlib.sha256(path.read_bytes()).hexdigest()==source['sha256']==row['input_sha256']
        if row['source'] not in loaded:
            raw=torch.load(path,map_location='cpu',weights_only=True);loaded[row['source']]={k:raw[k].numpy().astype(float) for k in ['y','x','a','raster']}
        raw=loaded[row['source']];ids=source['test'];n=source['neurons']
        split=[source[k] for k in ['train','validation','test']];assert set().union(*map(set,split))==set(range(len(raw['y']))) and sum(map(len,split))==len(raw['y'])
        assert np.allclose(raw['y'],raw['raster'].reshape(len(raw['y']),n,124,25).mean(-1),atol=1e-8)
        # Supplied baselines are checked from always-observed first40 bins.
        rate=np.maximum(raw['y'][:,:,:40].mean(-1,keepdims=True),.001);a=np.log(rate/(1-rate));assert np.allclose(a,raw['a'],atol=2e-6)
        saved=P/row['result_file'];assert hashlib.sha256(saved.read_bytes()).hexdigest()==row['sha256'];v=np.load(saved,allow_pickle=False)
        y=raw['y'][ids].reshape(-1,124);base=raw['a'][ids].reshape(-1,1);support=np.repeat(raw['x'][ids],n,axis=0)
        assert np.array_equal(v['y'],y) and np.array_equal(v['baseline'],base) and np.array_equal(v['support'],support)
        assert np.array_equal(v['test_trial_ids'],np.repeat(ids,n)) and np.array_equal(v['neuron_ids'],np.tile(np.arange(n),len(ids)))
        h=v['kernels'];assert h.shape==(3,24) and (h>=0).all() and np.allclose(np.linalg.norm(h,axis=1),1,atol=1e-12)
        logits=v['logits'];assert logits.shape==(6,6,len(y),124) and np.isfinite(logits).all()
        for ci,condition in enumerate(row['conditions']):
            observed=np.ones_like(y,dtype=bool)
            for j,trial in enumerate(ids):observed[j*n:(j+1)*n,source['test_masks'][str(trial)][condition]]=False
            assert np.array_equal(v['observed'][ci],observed) and observed[:,:40].all()
            for i in range(len(y)):
                matrix=matrix_for(h,support[i]);gram=matrix[observed[i]].T@matrix[observed[i]]
                singular=np.sqrt(np.maximum(np.linalg.eigvalsh(gram),0))[::-1]
                assert np.allclose(v['singular_values'][ci,i],singular,atol=3e-8,rtol=1e-7)
            for pi,policy in enumerate(row['policies']):
                z=logits[ci,pi];ce=np.logaddexp(0,z)-y*z;prob=sigmoid(z)
                expected=np.stack([(ce*~observed).sum(-1)/(~observed).sum(-1),(((prob-y)**2)*~observed).sum(-1)/(~observed).sum(-1),(ce*observed).sum(-1)/observed.sum(-1)],axis=-1)
                assert np.allclose(v['metrics'][ci,pi],expected,atol=1e-9,rtol=1e-8)
                assert np.allclose(row['means'][ci][pi],expected.mean(0),atol=1e-9,rtol=1e-8)
                metric_rows+=len(y)
                for i in sorted({0,len(y)-1}):
                    reference_logits=reference(matrix_for(h,support[i]),y[i],base[i,0],observed[i],policy)
                    error=float(np.max(np.abs(reference_logits-z[i])));assert error<5e-7,(row['source'],row['seed'],condition,policy,error)
                    max_error=max(max_error,error);comparisons+=1
        assert all(np.array_equal(logits[c,5],logits[0,5]) for c in range(6))
    result={'passed':True,'source_records':120,'all_metric_rows_reconstructed':metric_rows,'selected_numpy_inference_cases':comparisons,'max_logit_difference':max_error,'inference_tolerance':5e-7,'scope':'All saved inputs, split/mask boundaries, data units, baseline leakage boundaries, prediction metrics and means; separate NumPy first/last-row replay for every source/seed/condition/policy. No independent retraining or biological interpretation validation.'}
    (P/'analysis/independent-check.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
