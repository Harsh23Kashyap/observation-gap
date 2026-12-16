"""Authored finite-difference check of masked binomial amplitude gradients."""
from pathlib import Path
import json
import numpy as np
rng=np.random.default_rng(123);matrix=rng.normal(size=(30,3));y=rng.random(30);mask=(rng.random(30)>.4);coef=rng.normal(size=3);baseline=-2
loss=lambda c:np.sum(mask*(np.logaddexp(0,matrix@c+baseline)-y*(matrix@c+baseline)))
z=matrix@coef+baseline;p=np.exp(-np.logaddexp(0,-z));gradient=matrix.T@(mask*(p-y));numeric=[]
for i in range(3):
 step=np.eye(3)[i]*1e-6;numeric.append((loss(coef+step)-loss(coef-step))/(2e-6))
error=float(np.max(np.abs(gradient-numeric)));assert error<1e-8
path=Path(__file__).resolve().parents[1]/'MASK_GRADIENT_CHECK.json';path.write_text(json.dumps({'passed':True,'authored_fixture':True,'natural_model_calls':0,'maximum_gradient_error':error,'tolerance':1e-8},indent=2)+'\n');print(error)
