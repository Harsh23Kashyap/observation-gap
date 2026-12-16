"""Deterministic display sample from saved results; never fit or choose by outcome."""
from pathlib import Path
import hashlib,json
import numpy as np
from check_outputs import matrix_for
P=Path(__file__).resolve().parents[1]
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def compact(v):
    if isinstance(v,np.ndarray):return np.round(v,10).tolist()
    return v
rows=[json.loads(x) for x in (P/'analysis/results.jsonl').read_text().splitlines()]
cohort={s['path']:s for s in json.loads((P/'COHORT.json').read_text())['files']}
index=[];max_residual=0
for row in rows:
    path=P/row['result_file'];assert digest(path)==row['sha256']
    with np.load(path,allow_pickle=False) as z:
        chosen=cohort[row['source']]['test'][:2]
        for i,(trial,neuron) in enumerate(zip(z['test_trial_ids'],z['neuron_ids'])):
            if int(trial) not in chosen:continue
            matrix=matrix_for(z['kernels'],z['support'][i]);active=np.flatnonzero(np.any(matrix!=0,axis=0));rank=int(np.linalg.matrix_rank(matrix[:,active])) if len(active) else 0
            coefficients=None
            if rank==len(active):
                coeff=np.zeros((6,6,3))
                if len(active):
                    coeff[:,:,active]=np.linalg.lstsq(matrix[:,active],(z['logits'][:,:,i]-z['baseline'][i,0]).reshape(36,124).T,rcond=None)[0].T.reshape(6,6,len(active))
                residual=float(np.max(np.abs(np.einsum('tk,cpk->cpt',matrix,coeff)+z['baseline'][i,0]-z['logits'][:,:,i])))
                assert residual<1e-9;max_residual=max(max_residual,residual);coefficients=compact(coeff)
            key=hashlib.sha256(f'{row["result_file"]}:{i}'.encode()).hexdigest()[:16]
            label=Path(row['source']).name.replace('_CommonFormat_verified_25msbinres_general_format_processed_kernellength24_kernelnum3_trainready.pt','').replace('_trainready.pt','')
            body={'id':key,'kind':row['kind'],'source':label,'source_path':row['source'],'trial':int(trial),'neuron':int(neuron),'seed':row['seed'],'input_sha256':row['input_sha256'],'result_sha256':row['sha256'],'y':compact(z['y'][i]),'baseline':float(z['baseline'][i,0]),'observed':z['observed'][:,i].tolist(),'logits':compact(z['logits'][:,:,i]),'metrics':compact(z['metrics'][:,:,i]),'observed_singular_values':compact(z['singular_values'][:,i]),'full_singular_values':compact(np.linalg.svd(matrix,compute_uv=False)),'active_columns':active.tolist(),'full_active_rank':rank,'coefficients':coefficients,'design':compact(matrix)}
            body['source']=('Released dopamine simulation' if row['kind']=='simulation' else label.split('_Common')[0])
            file=f'blocks/{key}.json';target=P/'site'/file;target.write_text(json.dumps(body,separators=(',',':'))+'\n')
            index.append({k:body[k] for k in ['id','kind','source','trial','neuron','seed']}|{'file':file,'sha256':digest(target)})
assert len(index)==474,len(index)
data={'cases':index,'conditions':rows[0]['conditions'],'policies':rows[0]['policies'],'aggregate':json.loads((P/'analysis/aggregate.json').read_text()),'sample_rule':'First two hash-ordered test trials per source, all seeds and simulation neurons; 474 display cases. Full results use the complete test cohort.','source_evidence_sha256':digest(P/'analysis/results.jsonl'),'license':'Adapted released data CC BY 4.0, DOI 10.17632/rzfyr2886h.1; code MIT.'}
target=P/'site/data.json';target.write_text(json.dumps(data,separators=(',',':'))+'\n');(P/'site/data.sha256').write_text(digest(target)+'\n')
(P/'analysis/projection-check.json').write_text(json.dumps({'cases':len(index),'outcome_selection':False,'max_linear_decomposition_residual':max_residual,'decomposition_scope':'Least-squares recovery of saved logit contributions only for full active-design rank; not original saved amplitudes or latent truth.'},indent=2)+'\n')
print('Projected',len(index),'cases; max logit decomposition residual',max_residual)
