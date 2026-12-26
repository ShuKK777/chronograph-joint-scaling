"""Fold-local H1 ridge and validation-only utility selection. One continuous test book."""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
from plan import (COST,SCALE,SEEDS,YEARS,FOLDS,BATCH,UPDATES,Cell,cells,annual,
                  cut,panel,split,select)
from sensitivity import Market,plain

BLENDS = (0.,.25,.5,.75,1.)
BUDGETS = ('updates','clock')

def market(a,days):
    assert np.all(np.diff(days)==1)
    ids = a['pool'][days]
    unique,local = np.unique(ids,return_inverse=True)
    pnl = a['pnl'][days]
    ref = np.take_along_axis(pnl,ids,1).mean(1,dtype=float)
    risk = np.take_along_axis(a['risk'][days],ids,1).astype(float)*100
    return Market(local.reshape(ids.shape),risk,
                  np.ascontiguousarray(a['execution'][days][:,unique]),
                  np.ascontiguousarray(pnl[:,unique],float),ref,1)

def standard(x,mask=None):
    if mask is None:
        x = x-x.mean(1,keepdims=True)
        return x/x.std(1,keepdims=True).clip(min=1e-10)
    n = mask.sum(1,keepdims=True).clip(min=1)
    x = (x-(x*mask).sum(1,keepdims=True)/n)*mask
    return x/np.sqrt((x*x).sum(1,keepdims=True)/n).clip(min=1e-10)

def ridge(z,y,m):
    # Equal date weight, no intercept after centering. Only OOF train arrays.
    k = z.shape[-1]
    gram,b = np.zeros((k,k)),np.zeros(k)
    for start in range(0,len(z),32):
        sl = slice(start,start+32)
        ok = m[sl]
        n = ok.sum(1,keepdims=True).clip(min=1)
        x = z[sl].astype(float)
        x = (x-(x*ok[...,None]).sum(1,keepdims=True)/n[...,None])*ok[...,None]
        x = (x/np.sqrt(n[...,None])).reshape(-1,k)
        target = (standard(y[sl].astype(float),ok)/np.sqrt(n)).ravel()
        gram += x.T@x
        b += x.T@target
    return np.linalg.solve(gram+0.1*len(z)*np.eye(k),b)

def signals(z,w):
    h = standard(z[...,0].astype(float))
    r = standard(np.einsum('tnk,k->tn',z,w))
    return h,r

def choose(ztrain,ytrain,mtrain,zval,vm):
    w = ridge(ztrain,ytrain,mtrain)
    h,r = signals(zval,w)
    u = [plain(vm,SCALE*standard((1-a)*h+a*r),COST)[0] for a in BLENDS]
    assert np.isfinite(u).all()
    return w,BLENDS[np.argmax(u)],u

def readouts(z,w,alpha):
    h,r = signals(z,w)
    return dict(h1=SCALE*h,ridge=SCALE*r,blend=SCALE*standard((1-alpha)*h+alpha*r))

def persistence(ids,z):
    # Compare only securities present on both dates; pool columns are ranks, not IDs.
    res = []
    for i in range(1,len(ids)):
        _,l,r = np.intersect1d(ids[i-1],ids[i],assume_unique=True,return_indices=True)
        if len(l)>1:
            x = standard(z[i-1,l].T.astype(float))
            y = standard(z[i,r].T.astype(float))
            res.append((x*y).mean(1))
    return np.mean(res,axis=0)

def book(m,mu,y,ok):
    u,_,net,turn,_,_ = plain(m,np.ascontiguousarray(mu,float),COST)
    a = net-m.ref
    daily = 1e4*(a-5*a*a)
    np.testing.assert_allclose(daily.mean(),u,atol=1e-9)
    ic = (standard(mu,ok)*standard(y,ok)).sum(1)/ok.sum(1).clip(min=1)
    return np.stack([daily,net,a,turn,ic],1)
