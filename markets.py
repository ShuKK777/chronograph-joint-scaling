"""Schedules and input validation for independent markets and pooled H1 refits."""
import os, json
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd

NAMES=('cn','us_equities','us_etf')
BASE=(800,500,80)
SIZES=((200,400,800,1200),(125,250,500,700),(32,48,80,100))
ARCH=('1x64','1x256','2x128','2x512','4x512','4x512r')
TIMEZONES=('Asia/Shanghai','America/New_York','America/New_York')
FIRST=80
YEARS=tuple(range(2022,2027))
STUDY=os.getenv('JSTUDY','cn')
INDEX=STUDY in ('indices','indices_close')
KIND='close' if STUDY=='indices_close' else 'open'
if INDEX:
    NAMES=('csi800','sp500')
    BASE=(800,500)
    SIZES=((200,800),(125,500))
elif STUDY not in (*NAMES,'focus'):
    raise ValueError(STUDY)
FOCUS=STUDY=='focus' or INDEX
TARGET='cn' if FOCUS else STUDY
DRAWS=32
BATCH=32

@dataclass(frozen=True)
class Job:
    arch:str
    mode:str
    targets:tuple
    size:int=0

    @property
    def key(self):
        return self.arch+'_'+self.mode+'_'+'-'.join(str(i) for i in self.targets)+'_'+str(self.size)

    @property
    def sources(self):
        return tuple(range(len(NAMES))) if self.mode=='adapt' else self.targets

    @property
    def years(self):
        return YEARS

def jobs():
    result=[]
    for arch in ARCH:
        if INDEX:
            for i,(small,_) in enumerate(SIZES):
                result.extend([Job(arch,'width',(i,),small),Job(arch,'width',(i,)),Job(arch,'adapt',(i,))])
            result.append(Job(arch,'pool',(0,1)))
            continue
        for i,sizes in enumerate(SIZES):
            result.extend(Job(arch,'width',(i,),n) for n in sizes)
            result.append(Job(arch,'thin',(i,),sizes[0]))
            result.append(Job(arch,'adapt',(i,)))
        result.extend(Job(arch,'deep',(0,),n) for n in (800,1600,3200))
        result.extend([Job(arch,'pool',(0,1)),Job(arch,'pool',(0,1,2))])
    return result

TOTAL=len(jobs())*8*len(YEARS) if FOCUS else 8472

def utc(dates,market,clock):
    # Scheduled US close is deliberately late for early closes. No intraday joins.
    return (pd.DatetimeIndex(dates)+pd.Timedelta(clock)).tz_localize(TIMEZONES[market]).tz_convert('UTC').asi8

def calendars(dates,i):
    return (utc(dates,i,'15:00:00' if i==0 else '16:00:00'),utc(dates,i,'09:30:00'))

def eligible(timestamps,year,wide=None):
    close,opening=timestamps
    freeze=pd.Timestamp(year=year,month=1,day=1,tz='UTC').value
    t=np.arange(FIRST,len(close)-21)
    t=t[(close[t]<freeze)&(opening[t+21]<freeze)]
    if wide is not None:
        t=t[wide[t,-1]>=0]
    if len(t)<32:
        raise ValueError('Too few eligible dates')
    return t

def sources(job,seed,year,steps=2048):
    # Homogeneous-market updates. Randomized permutation of complete cycles.
    rng=np.random.default_rng([seed,year,4701])
    n=len(job.sources)
    ids=np.concatenate([rng.permutation(job.sources) for _ in range((steps+n-1)//n)]).astype('i')
    if job.mode=='adapt':
        ids[steps//2:]=job.targets[0]
    return ids[:steps]

def schedule(job,tables,seed,year,steps=2048):
    src=sources(job,seed,year,steps)
    batch=np.empty((steps,BATCH),'i')
    cols=np.empty((steps,BATCH,DRAWS) if INDEX else (steps,DRAWS),'i')
    for i in job.sources:
        ix=np.flatnonzero(src==i)
        days=eligible(tables[i]['time'],year,tables[i]['ranked'] if job.mode=='deep' else None)
        n=len(ix)*BATCH
        rng=np.random.default_rng([seed,year,i,130])
        batch[ix]=np.concatenate([rng.permutation(days) for _ in range(n//len(days)+1)])[:n].reshape(-1,BATCH)
        width=job.size or BASE[i]
        # Thin: restrict to preselected random liquidity positions within the base, not top n.
        choices=np.arange(width)
        if job.mode=='thin':
            choices=np.random.default_rng([seed,i,501]).permutation(BASE[i])[:width]
        rng=np.random.default_rng([seed,year,i,212])
        draws=np.stack([rng.choice(choices,DRAWS,replace=False) for _ in ix])
        if INDEX:
            # Uniform rotation over all share classes present on each date.
            available=tables[i]['width'][batch[ix]]
            assert available.min()>=width
            if job.size:
                available=np.full_like(available,width)
            shift=np.random.default_rng([seed,year,i,213]).integers(available)
            cols[ix]=(draws[:,None,:]+shift[:,:,None])%available[:,:,None]
        else:
            cols[ix]=draws
    return src,batch,cols

def load(root,i,keys):
    return {k:np.load(root/NAMES[i]/(k+'.npy'),mmap_mode='r') for k in keys.split()}

def tables(root):
    out=[]
    for i in range(len(NAMES)):
        a=load(root,i,'dates ranked')
        a['time']=calendars(a['dates'],i)
        if INDEX:
            a['width']=(a['ranked']>=0).sum(1)
            if KIND=='close':
                a['time']=(a['time'][0],)*2
        out.append(a)
    return out

def audit(root):
    from matrix import grid,choose_days,annual,cut
    meta=json.loads((root/'features.json').read_text())
    assert [n for j,n in enumerate(meta['cn']) if j not in (16,17,21)]==meta['us_equities']==meta['us_etf']
    assert len(meta['us_etf'])==22
    rows=[]
    for i,a in enumerate(tables(root)):
        dates,r=a['dates'],a['ranked']
        z=load(root,i,'pool X state y mask wide_y wide_mask')
        assert z['X'].shape[-1]==len(meta[NAMES[i]])
        assert (np.diff(a['time'][0])>0).all()
        assert (a['time'][0]>a['time'][1]).all()
        w=BASE[i]
        index=np.argsort(r[FIRST:,:w],axis=1)
        for k,b in [('ranked','pool'),('wide_y','y'),('wide_mask','mask')]:
            x=r if k=='ranked' else z[k]
            ref=z[b] if b=='pool' else z[b][...,0]
            np.testing.assert_array_equal(np.take_along_axis(x[FIRST:,:w],index,1),ref[FIRST:])
        assert (r[FIRST:,max(SIZES[i])-1]>=0).all()
        if i==0:
            h=load(root,i,'hs300_stamp hs300')
            active=dates>='2022'
            lag=dates[active].astype('datetime64[D]')-h['hs300_stamp'][active]
            assert (lag>=np.timedelta64(31,'D')).all() and (lag<=np.timedelta64(80,'D')).all()
            assert (h['hs300'][active]>=0).all()
        for year in range(2019,2027):
            t=eligible(a['time'],year)
            pred=annual(dates,year)
            assert t[-1]+21<cut(dates,year)==pred[0]
            for c in grid():
                if year in c.years:
                    # Sampling variants use a common admissible range.
                    if c.sampler in ('spaced','recent') or not c.n:
                        sub=choose_days(dates,z['state'],year,c,42)
                        assert np.isin(sub,t).all()
            deep=len(eligible(a['time'],year,r)) if i==0 and year in YEARS else 0
            rows.append(dict(market=NAMES[i],year=year,n=len(t),n_deep=deep,
                last_signal=dates[t[-1]],last_exit_utc=str(pd.Timestamp(a['time'][1][t[-1]+21],tz='UTC')),
                first_prediction_utc=str(pd.Timestamp(a['time'][0][pred[0]],tz='UTC'))))
    return pd.DataFrame(rows)

if __name__=='__main__':
    print(audit(Path(os.environ['JOINT_V5'])).to_string(index=False))
