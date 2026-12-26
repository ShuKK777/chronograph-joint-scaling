"""One isolated learner per annual fold, one process per paired GPU seed."""
import copy
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import numpy as np
import torch
from matrix import (V5,BANK,SEEDS,FOLDS,YEARS,STEPS,BATCH,EPOCHS,TAGS,MICRO,
                    Spec,annual,choose_days,cut,grid,input_count,stream,train_days)
import fit
import plan

def optimizer(net):
    return torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001)

def derivatives(p,net,idx):
    net.zero_grad(set_to_none=True)
    value=0.
    for j in idx.split(MICRO):
        term=fit.loss(net,p.inputs(j),p.y[j],p.m[j])*(len(j)/len(idx))
        term.backward()
        value=value+term.detach()
    return value

def step(p,net,opt,j):
    torch.cuda.synchronize()
    start=time.perf_counter()
    value=derivatives(p,net,j)
    torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    torch.cuda.synchronize()
    return time.perf_counter()-start,float(value)

def pass_boundary(n):
    q,r=divmod(EPOCHS*n,BATCH)
    assert 0<q and q+bool(r)<=STEPS[-1]
    return q,r

def clock_index(times,cap):
    i=int(np.searchsorted(times,cap,side='right'))
    if i==0 or (i==len(times) and times[-1]<cap):
        raise ValueError('clock budget is outside recorded trajectory')
    return i

def capture(p,spec,seed,batches,n,cap):
    torch.manual_seed(seed)
    model=fit.Net(p.x.shape[-1],spec.net).to(p.x.device)
    opt=optimizer(model)
    idx=torch.as_tensor(batches,device=p.x.device)
    derivatives(p,model,idx[0])  # No parameter update.
    model.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    seconds,losses,snaps=[],[],{}
    partial_time=0.
    q,r=pass_boundary(n)
    backup={k:torch.empty_like(t) for k,t in model.state_dict().items()}
    def save(tag,count,t,state):
        snaps[tag]=(count,t,{k:v.detach().cpu().clone() for k,v in state.items()})
    for i,j in enumerate(idx,1):
        if cap is not None and 'clock' not in snaps:
            for k,v in model.state_dict().items():
                backup[k].copy_(v)
        dt,value=step(p,model,opt,j)
        seconds.append((seconds[-1] if seconds else 0.)+dt)
        losses.append(value)
        if i in STEPS:
            save(f's{i}',i*BATCH,seconds[-1],model.state_dict())
        if cap is None and i==256:
            cap=seconds[-1]
            snaps['clock']=snaps['s256']
        if cap is not None and 'clock' not in snaps and seconds[-1]>cap:
            if i<=1:
                raise RuntimeError('infeasible clock allowance')
            save('clock',(i-1)*BATCH,seconds[-2],backup)
        if i==q:
            if r:
                # Fork exactly one short terminal update. Never mutate the main Adam moments.
                branch=fit.Net(p.x.shape[-1],spec.net).to(p.x.device)
                branch.load_state_dict(model.state_dict())
                aux=optimizer(branch)
                aux.load_state_dict(copy.deepcopy(opt.state_dict()))
                partial_time,_=step(p,branch,aux,idx[q,:r])
                save('pass8',n*EPOCHS,seconds[-1]+partial_time,branch.state_dict())
                del aux,branch
            else:
                save('pass8',n*EPOCHS,seconds[-1],model.state_dict())
    assert set(snaps)==set(TAGS) and np.isfinite(losses).all()
    assert clock_index(seconds,cap)*BATCH==snaps['clock'][0]
    return model,snaps,dict(cap=cap,partial_time=partial_time,peak=torch.cuda.max_memory_allocated()),seconds,losses

def evaluate_prefix(p,net,spec,pred,probe,year,folder,batches,snaps):
    info,aliases={},{}
    for tag in TAGS:
        count,t,state=snaps[tag]
        if count in aliases:
            info[tag]=info[aliases[count]]
            continue
        aliases[count]=tag
        net.load_state_dict(state)
        scores,geo=fit.predict(net,p,pred)
        # H1-only comparisons never need the other output columns for a second stage.
        kept=scores if spec.blend else scores[...,:1].copy()
        np.save(folder/f'{tag}.npy',kept)
        seen=np.unique(batches.ravel()[:count])
        stats=plan.diversity(p.dates,p.state,year,seen)
        grad=fit.probe(net,p,probe) if year in YEARS else {}
        info[tag]=dict(file=tag,draws=count,steps=(count+BATCH-1)//BATCH,
                       seconds=t,input_days=input_count(seen),geometry=geo,
                       gradient=grad,probe_seen=float(np.isin(probe,seen).mean()),**stats)
    return info

def one(p,folder,spec,seed,year,cap):
    dates=p.dates
    pred=annual(dates,year)
    days=choose_days(dates,p.state,year,spec,seed)
    batches=stream(days,seed)
    probe=train_days(dates,year,'all')[-32:].reshape(8,4)
    assert max(probe.max(),batches.max())+21<cut(dates,year)==pred.min()
    net,snaps,meta,times,losses=capture(p,spec,seed,batches,len(days),cap)
    np.savez(folder/'audit.npz',eligible=days,batches=batches,seconds=times,losses=losses,
             pred=pred,probe=probe)
    details=evaluate_prefix(p,net,spec,pred,probe,year,folder,batches,snaps)
    meta.update(seed=seed,year=year,cell=spec.key,params=sum(v.numel() for v in net.parameters()),
                n=len(days),points=details)
    (folder/'record.json').write_text(json.dumps(meta,allow_nan=False))
    return meta
