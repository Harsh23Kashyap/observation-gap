"""Frozen six-fit CPU experiment; save first outputs and refuse overwrite."""
from pathlib import Path
import hashlib,json,time
import numpy as np
import torch
from dense_model import design,infer
P=Path(__file__).resolve().parents[1]
COHORT=json.loads((P/'COHORT.json').read_text())
POLICIES=['masked100','interpolate100','baseline100','zero100','masked1000','full100']

def load(source):
    path=P/source['path'];assert hashlib.sha256(path.read_bytes()).hexdigest()==source['sha256']
    raw=torch.load(path,map_location='cpu',weights_only=True)
    return {k:raw[k].to(torch.float64) for k in ['y','x','a']}

def batch(data,indices):
    y=data['y'][indices];a=data['a'][indices];x=data['x'][indices];n=y.shape[1]
    return y.reshape(-1,124),a.reshape(-1,1),x.repeat_interleave(n,dim=0)

def train(kind,sources,seed,out,log):
    torch.manual_seed(seed)
    kernels=torch.nn.Parameter(torch.nn.functional.normalize(torch.randn(3,24,dtype=torch.float64).clamp_min(0),dim=-1))
    optimizer=torch.optim.Adam([kernels],lr=.01,eps=.001,weight_decay=0)
    loaded=[(source,load(source)) for source in sources];losses=[];validation=[]
    for epoch in range(15):
        seen=[]
        for source,data in loaded:
            ids=source['train'];order=torch.randperm(len(ids)).tolist()
            for start in range(0,len(ids),32):
                indices=[ids[i] for i in order[start:start+32]];y,a,supp=batch(data,indices)
                _,z=infer(design(kernels,supp,124),y,a)
                loss=torch.nn.functional.binary_cross_entropy_with_logits(z,y)
                assert torch.isfinite(loss)
                optimizer.zero_grad(set_to_none=True);loss.backward();assert torch.isfinite(kernels.grad).all();optimizer.step()
                with torch.no_grad():
                    kernels.clamp_min_(0);assert (kernels.norm(dim=-1)>0).all();kernels.copy_(torch.nn.functional.normalize(kernels,dim=-1))
                seen.append(float(loss.detach()))
        vals=[]
        with torch.no_grad():
            for source,data in loaded:
                y,a,supp=batch(data,source['validation']);_,z=infer(design(kernels,supp,124),y,a)
                vals.append(float(torch.nn.functional.binary_cross_entropy_with_logits(z,y)))
        losses.append(float(np.mean(seen)));validation.append(vals)
        np.savez_compressed(out/f'{kind}-{seed}-epoch{epoch+1:02}.npz',kernels=kernels.detach().numpy(),training_loss=np.array(losses),validation_loss=np.array(validation))
        log.write(json.dumps({'kind':kind,'seed':seed,'epoch_complete':epoch+1,'training_batches':len(seen),'finite':True})+'\n');log.flush();print(kind,seed,f'epoch{epoch+1}/15',flush=True)
    return kernels.detach(),loaded

def evaluate(kind,loaded,kernels,seed,folder,stream):
    for source,data in loaded:
        ids=source['test'];neurons=source['neurons'];y,a,supp=batch(data,ids);matrix=design(kernels,supp,124)
        with torch.no_grad():_,full=infer(matrix,y,a)
        predictions=[];metrics=[];all_masks=[];ranks=[]
        for condition in COHORT['conditions']:
            mask=torch.ones_like(y)
            for j,trial in enumerate(ids):mask[j*neurons:(j+1)*neurons,source['test_masks'][str(trial)][condition]]=0
            observed=mask.numpy().astype(bool)
            interp=y.numpy().copy()
            for i in range(len(y)):interp[i,~observed[i]]=np.interp(np.where(~observed[i])[0],np.where(observed[i])[0],interp[i,observed[i]])
            values=[];measures=[]
            for policy in POLICIES:
                with torch.no_grad():
                    if policy=='full100':z=full
                    elif policy.startswith('masked'):_,z=infer(matrix,y,a,mask,iterations=1000 if policy=='masked1000' else 100)
                    else:
                        fill=torch.as_tensor(interp) if policy=='interpolate100' else torch.sigmoid(a).expand_as(y) if policy=='baseline100' else torch.zeros_like(y)
                        filled=torch.where(mask.bool(),y,fill);_,z=infer(matrix,filled,a)
                    assert torch.isfinite(z).all()
                    ce=torch.nn.functional.softplus(z)-y*z;prob=torch.sigmoid(z)
                    hidden_count=(1-mask).sum(-1);observed_count=mask.sum(-1)
                    measures.append(torch.stack([(ce*(1-mask)).sum(-1)/hidden_count,(((prob-y)**2)*(1-mask)).sum(-1)/hidden_count,(ce*mask).sum(-1)/observed_count],dim=-1).numpy())
                    values.append(z.numpy())
            predictions.append(np.stack(values));metrics.append(np.stack(measures));all_masks.append(observed)
            ranks.append(np.array([np.linalg.svd(m[obs],compute_uv=False) for m,obs in zip(matrix.numpy(),observed)]))
        name=f'{kind}-{seed}-{hashlib.sha256(source["path"].encode()).hexdigest()[:12]}.npz'
        path=folder/name
        assert not path.exists()
        np.savez_compressed(path,logits=np.stack(predictions),metrics=np.stack(metrics),observed=np.stack(all_masks),singular_values=np.stack(ranks),y=y.numpy(),baseline=a.numpy(),support=supp.numpy(),kernels=kernels.numpy(),test_trial_ids=np.repeat(ids,neurons),neuron_ids=np.tile(np.arange(neurons),len(ids)))
        summary={'kind':kind,'seed':seed,'source':source['path'],'input_sha256':source['sha256'],'test_source_trials':len(ids),'neurons':neurons,'test_rows':len(y),'conditions':COHORT['conditions'],'policies':POLICIES,'metrics_order':['hidden_cross_entropy','hidden_mse','observed_cross_entropy'],'result_file':'analysis/predictions/'+name,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'means':np.stack(metrics).mean(axis=2).tolist()}
        stream.write(json.dumps(summary,separators=(',',':'))+'\n');stream.flush();print(kind,seed,'saved source',source['path'].split('/')[-1][:24],flush=True)

if __name__=='__main__':
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    out=P/'analysis';assert not out.exists(),'Never overwrite/restart a first collection.';out.mkdir();checkpoints=out/'checkpoints';checkpoints.mkdir();predictions=out/'predictions';predictions.mkdir()
    (P/'ENVIRONMENT.json').write_text(json.dumps({'torch':torch.__version__,'numpy':np.__version__,'dtype':'float64 kernels/data, float32 FISTA momentum','cpu_only':True,'threads':2,'deterministic_algorithms':True,'model_calls_started_after_protocol':True},indent=2)+'\n')
    groups={'biological':[s for s in COHORT['files'] if s['neurons']==1],'simulation':[s for s in COHORT['files'] if s['neurons']==40]}
    completed=[]
    with (out/'training-progress.jsonl').open('x') as log:
        for kind,sources in groups.items():
            for seed in COHORT['model_initialization_seeds']:
                kernels,loaded=train(kind,sources,seed,checkpoints,log);completed.append((kind,loaded,kernels,seed))
    # Inspect no test outcomes until all registered fits finish.
    with (out/'results.jsonl').open('x') as stream:
        for kind,loaded,kernels,seed in completed:evaluate(kind,loaded,kernels,seed,predictions,stream)
    (out/'COMPLETE.json').write_text(json.dumps({'terminal':True,'fits':6,'source_records':120,'test_trials_biological_per_seed':1744,'test_trials_simulation_per_seed':10,'no_rerun':True},indent=2)+'\n');print('TERMINAL COMPLETE',flush=True)
