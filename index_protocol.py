"""Point-in-time control panels, nontrading intervals and settlement stress."""
from pathlib import Path
import numpy as np
import pandas as pd

TRANSFER=('csi1000','sp1000')
GROUPS=(('csi800','csi300','csi500','csi1000'),('sp500','dow30','sp1000'))
INDEX_BOOKS=sum(GROUPS,())

def owner(name):
    return next(i for i,g in enumerate(GROUPS) if name in g)

def parent_book(name):
    return name if name in TRANSFER else GROUPS[owner(name)][0]

def data(root,name,k):
    return np.load(Path(root)/parent_book(name)/(k+'.npy'),mmap_mode='r')

def ids_at(root,name):
    parent=parent_book(name)
    if name==parent:
        return data(root,name,'ranked')
    # Use previous trading session's snapshot. Negative positions are padding only.
    mask=data(root,name,name)
    out=np.full((len(mask),mask.sum(1).max()),-1,'i')
    for t in range(1,len(mask)):
        ids=np.flatnonzero(mask[t-1])
        out[t,:len(ids)]=ids
    return out

def label(quote,ids):
    t=np.arange(len(ids)-2)[:,None]
    keys=ids[:-2].clip(min=0)
    a,b=quote[t+1,keys],quote[t+2,keys]
    m=np.zeros_like(ids,bool)
    m[:-2]=(ids[:-2]>=0)&(a>0)&(b>0)
    y=np.zeros(ids.shape,'f')
    y[:-2]=np.where(m[:-2],b/np.where(m[:-2],a,1.)-1.,0.)
    return y[...,None],m[...,None]

def settlements(quote,terminal,members,us,wait=20):
    # No look ahead to "last ever print". Recognize a provisional cash event
    # only after a name is outside the roster and has not printed for 20 sessions.
    flags=terminal.copy()
    stale=np.zeros(quote.shape[1],int)
    active=np.zeros_like(stale,bool)
    for t in range(len(quote)):
        active |= members[t]
        stale=np.where(quote[t]>0,0,stale+1)
        if us:
            flags[t]|=active & ~members[t] & (stale>=wait)
        active[flags[t]]=False
    return flags

def mark_returns(quote,close,flags,zero=False):
    # Mark frozen positions at their last valid execution quote until reopening.
    marks=pd.DataFrame(quote).ffill().to_numpy(copy=True)
    cash=pd.DataFrame(close).ffill().values
    marks[flags]=0. if zero else cash[flags]
    ret=np.zeros_like(quote)
    a,b=marks[1:-1],marks[2:]
    ok=(a>0)&np.isfinite(b)&~flags[1:-1]
    ret[:-2]=np.where(ok,b/np.where(ok,a,1.)-1.,0.)
    assert np.isfinite(ret).all() and ret.min()>=-1
    return ret

def panel(root,name,kind):
    get=lambda k:data(root,name,k)
    quote=get(kind+'_quote')
    ids=ids_at(root,name)
    y,m=label(quote,ids)
    # Same issuer exit policy for the primary pool and its diagnostic subsets.
    i=owner(name)
    flags=settlements(quote,get('terminal'),get(parent_book(name)),i==1)
    cash=get('close_quote')
    return dict(dates=get('dates'),pool=ids,y=y,mask=m,risk=get('risk'),
                allowed=get(kind+'_allowed'),flags=flags,cap=.05 if name=='dow30' else .02,
                pnl=mark_returns(quote,cash,flags),stress=mark_returns(quote,cash,flags,True))

def make_market(a,days,stress=False):
    from sensitivity import Market
    assert np.all(np.diff(days)==1) and days[-1]+2<len(a['dates'])
    raw=a['pool'][days]
    valid=raw>=0
    # One extra security with no holdings, no fills and a dominated score.
    n=a['pnl'].shape[1]
    ix=np.where(valid,raw,n)
    pnl=a['stress' if stress else 'pnl'][days]
    ref=(np.take_along_axis(pnl,raw.clip(min=0),axis=1)*valid).sum(1,dtype=float)/valid.sum(1)
    diag=np.take_along_axis(a['risk'][days],raw.clip(min=0),axis=1).astype(float)*100.
    allowed=np.pad(a['allowed'][days+1],((0,0),(0,1),(0,0)))
    ends=np.pad(a['flags'][days+2],((0,0),(0,1)))
    assert valid.sum(1).min()*a['cap']>=1
    m=Market(ix,diag,allowed,np.pad(pnl.astype(float),((0,0),(0,1))),ref,1)
    return m,valid,ends,a['cap']

def evaluate(layout,signal,y=None,mask=None):
    from sensitivity import sweep
    from evaluate import standard,COST,SCALE
    market,active,ends,cap=layout
    mu=standard(signal.astype(float),active)*SCALE
    mu[~active]=-1.
    assert np.isfinite(mu).all() and (mu[active]>-.2).all()
    u,_,net,turn,_,_=sweep(market,mu,np.empty((*mu.shape,0)),COST,cap=cap,ends=ends)
    if y is None:
        return u
    diff=net-market.ref
    daily=1e4*(diff-5*diff*diff)
    np.testing.assert_allclose(daily.mean(),u,atol=1e-8)
    ok=mask&active
    ic=(standard(mu,ok)*standard(y,ok)).sum(1)/ok.sum(1).clip(min=1)
    return np.stack([daily,net,diff,turn,ic],axis=1)

def check(root):
    for name in INDEX_BOOKS:
        dates=data(root,name,'dates')
        codes=data(root,name,'codes')
        ids=ids_at(root,name)
        membership=data(root,name,name)
        assert (dates[1:]>dates[:-1]).all() and len(np.unique(codes))==len(codes)
        assert (ids[0]==-1).all() and ids.max()<len(codes)
        fixed=dict(csi800=800,csi300=300,csi500=500,dow30=30,csi1000=1000)
        if name in fixed:
            assert (membership.sum(1)==fixed[name]).all()
        elif name=='sp1000':
            assert ((membership.sum(1)>=990)&(membership.sum(1)<=1010)).all()
        else:
            assert ((membership.sum(1)>=500)&(membership.sum(1)<=508)).all()
        seen=np.ones(len(codes),bool)
        if name in TRANSFER:
            assert np.isfinite(data(root,name,'X')).all()
            assert dates.searchsorted('2022')>=80
            assert (ids[dates>='2022',49]>=0).all()
            close=data(root,name,'close_quote')
            seen=close[0]>0
        for t in range(1,len(ids)):
            if name in TRANSFER:
                seen |= close[t]>0
            np.testing.assert_array_equal(np.sort(ids[t,ids[t]>=0]),np.flatnonzero(membership[t-1]&seen))
        for kind in ('open','close'):
            q=data(root,name,kind+'_quote')
            allowed=data(root,name,kind+'_allowed')
            assert not (allowed.any(2)&~(q>0)).any()
            y,ok=label(q,ids)
            assert np.isfinite(y).all() and not ok[-2:].any()
            print(name,kind,len(dates),'member-days',membership.sum(),'quotes',((q>0)&membership).sum())
        if name in ('sp500','csi800'):
            assert np.isfinite(data(root,name,'X')).all()
            assert (membership & (data(root,name,'close_quote')>0)).any(0).all()
            from markets import calendars,eligible,YEARS
            for year in YEARS:
                close,opening=calendars(dates,owner(name))
                for exit_time in (opening,close):
                    t=eligible((close,exit_time),year)
                    assert t[-1]+21<dates.searchsorted(str(year))
                    assert np.all(ids[t,499]>=0)
    for code,start,reopen in [('SBNY','2023-03-13','2023-03-28'),('SIVB','2023-03-10','2023-03-28'),
                              ('FRC','2023-05-01','2023-05-03')]:
        d=data(root,'sp500','dates')
        j=list(data(root,'sp500','codes')).index(code)
        for kind in ('open','close'):
            q=data(root,'sp500',kind+'_quote')[:,j]
            i,k=d.searchsorted([start,reopen])
            assert not np.isfinite(q[i:k]).any() and 0<q[k]<.2*q[i-1]

if __name__=='__main__':
    import os
    check(Path(os.environ['JOINT_V5']))
