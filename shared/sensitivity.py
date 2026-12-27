"""Streaming KKT forward derivatives for the diagonal L1 portfolio and actual fills.
No N x N Jacobian. mu and dmu are per decision, returns are per trading day.
"""
from typing import NamedTuple
import numpy as np
from numba import njit


class Market(NamedTuple):
    pool: np.ndarray      # decisions x K, global security indices
    diag: np.ndarray      # gamma * h * variance
    allowed: np.ndarray   # decisions x N x (buy,sell)
    pnl: np.ndarray       # days x N
    ref: np.ndarray       # daily benchmark
    h: int


@njit(cache=True)
def target_jvp(mu, dm, old, do, ids, diag, c, cap, q, dq):
    """Apply active-set derivatives of the budget multiplier to p tangent vectors."""
    k, p = dm.shape
    lo, hi = (mu-diag*cap).min()-c, mu.max()+c
    # Refine the dual analytically after discovering the active set.
    for _ in range(52):
        nu = .5*(lo+hi)
        mass = 0.
        for i in range(k):
            a = old[ids[i]]
            v = mu[i]-nu
            delta = v-diag[i]*a
            w = (v-c)/diag[i] if delta>c else (v+c)/diag[i] if delta < -c else a
            q[i] = max(0.,min(cap,w))
            mass += q[i]
        if abs(mass-1.) < 1e-13:
            break
        if mass>1.:
            lo = nu
        else:
            hi = nu
    free = 0
    stays = 0
    den = 0.
    dnu = np.zeros(p)
    moving = np.zeros(k,np.bool_)
    for i in range(k):
        j = ids[i]
        w = q[i]
        if w<=0. or w>=cap:
            for b in range(p):
                dq[i,b] = 0.
        elif abs(mu[i]-nu-diag[i]*old[j])<=c:
            stays += 1
            for b in range(p):
                dq[i,b] = do[j,b]
                dnu[b] += do[j,b]
        else:
            moving[i] = True
            den += 1./diag[i]
            free += 1
            for b in range(p):
                dnu[b] += dm[i,b]/diag[i]
    if den>0.:
        for i in range(k):
            if moving[i]:
                q[i] += (1.-mass)/(diag[i]*den)
                for b in range(p):
                    dq[i,b] = (dm[i,b]-dnu[b]/den)/diag[i]
    return free, stays


@njit(cache=True)
def sweep(mkt, mu, dmu, bps, length=0, mode='full', burn=8, state=None, cap=.02, ends=None):
    """Evaluate all dates once. Burn-in uses a differentiable, unscored prior prefix.
    'carry' preserves the exact forward state but drops sensitivities every L decisions.
    """
    pool, diag, allowed, pnl, ref, h = mkt
    m, k, p = dmu.shape
    days, n = pnl.shape
    assert mu.shape==(m,k) and days==h*m and k*cap>=1
    assert mode in ('full','cash','carry','burn') and bps>=0
    if mode=='full':
        length = m
    assert length>0
    c = bps/10000.
    if state is None:
        old, do = np.zeros(n), np.zeros((n,p))
    else:
        # Caller-owned streaming buffers, mutated through the end of this chunk.
        assert mode=='full'
        old, do = state
        assert old.shape==(n,) and do.shape==(n,p)
    q, dq = np.zeros(k),np.zeros((k,p))
    idx = np.full(n,-1,np.int64)
    grad, dr = np.zeros(p), np.zeros(p)
    net, vol = np.zeros(days), np.zeros(days)
    free, stay = np.zeros(m),np.zeros(m)
    d_sales, d_orders, d_cash, d_ratio = np.zeros(p),np.zeros(p),np.zeros(p),np.zeros(p)
    obj = 0.
    for start in range(0,m,length):
        if mode=='cash' or mode=='burn':
            old.fill(0.)
        if state is None:
            do.fill(0.)
        first = max(0,start-burn) if mode=='burn' else start
        for t in range(first,min(m,start+length)):
            ids = pool[t]
            nf, ns = target_jvp(mu[t],dmu[t],old,do,ids,diag[t],c,cap,q,dq)
            if t>=start:
                free[t],stay[t] = nf,ns
            for i in range(k):
                idx[ids[i]] = i
            sales, orders, wealth = 0.,0.,0.
            d_sales.fill(0.)
            d_orders.fill(0.)
            d_cash.fill(0.)
            for j in range(n):
                i = idx[j]
                if i<0 and old[j]==0.:
                    continue
                delta = (q[i] if i>=0 else 0.)-old[j]
                wealth += old[j]
                for b in range(p):
                    d_cash[b] -= do[j,b]
                if delta<0 and allowed[t,j,1]:
                    sales -= delta
                    for b in range(p):
                        d_sales[b] += do[j,b]-(dq[i,b] if i>=0 else 0.)
                elif delta>0 and allowed[t,j,0]:
                    orders += delta
                    for b in range(p):
                        d_orders[b] += dq[i,b]-do[j,b]
            cash = max(0.,1.-wealth+(1.-c)*sales)
            budget = max(1e-16,(1.+c)*orders)
            ratio = min(1.,cash/budget)
            d_ratio.fill(0.)
            if ratio<1. and cash>0. and orders>1e-16:
                for b in range(p):
                    d_ratio[b] = (d_cash[b]+(1.-c)*d_sales[b]-ratio*(1.+c)*d_orders[b])/budget
            for j in range(n):
                i = idx[j]
                if i<0 and old[j]==0.:
                    continue
                delta = (q[i] if i>=0 else 0.)-old[j]
                if delta<0 and allowed[t,j,1]:
                    old[j] = q[i] if i>=0 else 0.
                    for b in range(p):
                        do[j,b] = dq[i,b] if i>=0 else 0.
                elif delta>0 and allowed[t,j,0]:
                    old[j] += ratio*delta
                    for b in range(p):
                        do[j,b] += ratio*(dq[i,b]-do[j,b])+delta*d_ratio[b]
            for i in range(k):
                idx[ids[i]] = -1
            for day in range(t*h,(t+1)*h):
                volume = sales+orders*ratio if day==t*h else 0.
                r = -c*volume
                dr.fill(0.)
                if day==t*h:
                    for b in range(p):
                        dr[b] = -c*(d_sales[b]+ratio*d_orders[b]+orders*d_ratio[b])
                for j in range(n):
                    if old[j]>0.:
                        r += pnl[day,j]*old[j]
                        for b in range(p):
                            dr[b] += pnl[day,j]*do[j,b]
                assert np.isfinite(r) and r>-1.
                if t>=start:
                    net[day],vol[day] = r,volume
                    a = r-ref[day]
                    obj += a-5.*a*a
                    for b in range(p):
                        grad[b] += (1.-10.*a)*dr[b]
                for j in range(n):
                    if old[j]>0.:
                        old[j] *= (1.+pnl[day,j])/(1.+r)
                        if ends is not None and ends[day,j]:
                            # A terminal settlement transfers residual wealth to cash, not a trade.
                            assert p==0
                            old[j]=0.
                        for b in range(p):
                            do[j,b] = ((1.+pnl[day,j])*do[j,b]-old[j]*dr[b])/(1.+r)
    return obj*1e4/days,grad*1e4/days,net,vol,free,stay


def plain(mkt,mu,bps):
    return sweep(mkt,mu,np.empty((*mu.shape,0)),bps)
