"""Annual encoder refits. Each process owns one GPU and one paired seed."""
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from plan import (SEEDS,YEARS,FOLDS,WINDOW,BATCH,MICRO,UPDATES,Cell,cells,draws,
                  annual,panel,select,diversity,train_days,cut)

class Net(nn.Module):
    def __init__(self,f,c):
        super().__init__()
        self.c = c
        w = c.w
        self.inp = nn.Sequential(nn.Linear(f,w),nn.LayerNorm(w),nn.GELU())
        self.layers = nn.ModuleList(nn.GRU(w,w,batch_first=True) for _ in range(c.d))
        self.head = nn.Sequential(nn.LayerNorm(w),nn.Linear(w,w),nn.GELU(),nn.Linear(w,c.k))

    def forward(self,x):
        b,n,l,f = x.shape
        x = self.inp(x.reshape(b*n,l,f))
        hidden = []
        for i,gru in enumerate(self.layers):
            h = gru(x)[0]
            x = (h+x)*(2**-.5) if self.c.residual and i else h
            hidden.append(x[:,-1].reshape(b,n,-1))
        s = self.head(hidden[-1])
        z = (s-s.mean(1,True))/s.std(1,correction=0,keepdim=True).clamp_min(1e-6)
        return z,hidden

def ic(z,y,m):
    def center(t):
        return (t-(t*m).sum(1,True)/m.sum(1,True).clamp_min(1))*m
    return nn.functional.cosine_similarity(center(z),center(y),dim=1).mean()

def penalty(h):
    x = nn.functional.normalize(h-h.mean(1,True),dim=1,eps=1e-6)
    r = x.transpose(1,2)@x
    w = x.shape[-1]
    return (r-torch.diag_embed(r.diagonal(dim1=1,dim2=2))).square().sum()/(len(x)*w*(w-1))

def loss(model,x,y,m):
    c = model.c
    z,states = model(x)
    if c.repeat:
        y,m = y[...,:4].repeat(1,1,16),m[...,:4].repeat(1,1,16)
    obj = -ic(z,y[...,:c.k],m[...,:c.k])
    if c.decor:
        obj = obj + 0.1*penalty(states[-1])
    return obj

class Inputs:
    def __init__(self,root):
        a = panel('X dates pool state')
        self.dates,self.state = a['dates'],a['state']
        self.x,self.pool = [torch.tensor(a[k],device='cuda') for k in ('X','pool')]
        self.y,self.m = [torch.tensor(np.load(root/f'{k}.npy',mmap_mode='r'),device='cuda')
                         for k in ('labels','valid')]
        self.lag = torch.arange(1-WINDOW,1,device='cuda')
    def inputs(self,j):
        return self.x[j[:,None,None]+self.lag,self.pool[j].long()[:,:,None]]

def spectrum(cov):
    lam = np.maximum(np.linalg.eigvalsh(cov),0.)
    if lam.sum()==0:
        return dict(rank=0.,fraction=0.,participation=0.,top=0.)
    p = lam[lam>0]/lam.sum()
    r = float(np.exp(-p@np.log(p)))
    return dict(rank=r,fraction=r/len(lam),participation=float(1/(p@p)),top=float(p[-1]))

def probe(model,p,days):
    # Common H1 diagnostic, excluding the task-specific output layer and regularizer.
    model.train()
    params = list(model.inp.parameters())+list(model.layers.parameters())
    g = []
    for block in days:
        j = torch.as_tensor(block,device=p.x.device)
        z,_ = model(p.inputs(j))
        obj = -ic(z[...,:1],p.y[j,:,:1],p.m[j,:,:1])
        g.append(torch.cat([v.flatten() for v in torch.autograd.grad(obj,params)]))
    g = torch.stack(g)
    gram = (g@g.T).double().cpu().numpy()
    signal = float(gram.mean())
    trace = float((np.trace(gram)-len(g)*signal)/(len(g)-1))
    return dict(trace=trace,per_dim=trace/g.size(1),snr=signal/max(1e-24,trace))

@torch.no_grad()
def predict(model,p,days):
    model.eval()
    result = []
    cov = [0.]*(model.c.d+1)
    for part in range(0,len(days),MICRO):
        j = torch.as_tensor(days[part:part+MICRO],device=p.x.device)
        z,states = model(p.inputs(j))
        valid=None
        if getattr(p,'padded',False):
            valid=(p.pool[j]>=0)[...,None]
            count=valid.sum(1,True).clamp_min(1)
            z=(z-(z*valid).sum(1,True)/count)*valid
            z=z/(z.square().sum(1,True)/count).sqrt().clamp_min(1e-6)
        result.append(z.cpu().numpy())
        for i,h in enumerate(states+[z]):
            centered=h-h.mean(1,True) if valid is None else (h-(h*valid).sum(1,True)/count)*valid
            a = centered.flatten(0,1).double()
            cov[i] = cov[i]+a.T@a
    scores = np.concatenate(result)
    assert np.isfinite(scores).all()
    return scores,[spectrum(a.cpu().numpy()) for a in cov]
