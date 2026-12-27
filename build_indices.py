"""Offline build, using only the pinned archives listed in INDEX_SOURCES.json."""
from pathlib import Path
import argparse, json, hashlib
import numpy as np
import pandas as pd

# Source labels follow issuer histories. HWM, RTX, MDLZ identify earlier AA, UTX and KFT.
def dow(dates):
    names=set('HWM AXP BA BAC CAT CSCO CVX DD-201708 DIS GE HD HPQ IBM INTC JNJ JPM MDLZ KO MCD MMM MRK MSFT PFE PG T TRV RTX VZ WMT XOM'.split())
    events=[
        ('2012-09-24','MDLZ','UNH'),('2013-09-23','HWM BAC HPQ','GS NKE V'),
        ('2015-03-19','T','AAPL'),('2017-09-01','DD-201708','DD'),
        ('2018-06-26','GE','WBA'),('2019-04-02','DD','DOW'),
        ('2020-08-31','XOM PFE RTX','AMGN HON CRM'),('2024-02-26','WBA','AMZN'),
        ('2024-11-08','INTC DOW','NVDA SHW'),('2026-06-29','VZ','GOOGL')]
    rows=[]
    for date in dates:
        while events and events[0][0]<=date:
            _,remove,add=events.pop(0)
            assert set(remove.split())<=names
            names=names.difference(remove.split()).union(add.split())
        assert len(names)==30
        rows.append(names.copy())
    return rows

def intervals(dates,rows,inclusive):
    out=[set() for _ in dates]
    for code,start,end in rows:
        left=dates.searchsorted(str(start)[:10])
        right=len(dates) if pd.isna(end) else dates.searchsorted(str(end)[:10],side='right' if inclusive else 'left')
        for t in range(left,right):
            if code in out[t]:
                raise ValueError(('overlap',dates[t],code))
            out[t].add(code)
    return out

def member_panel(sets,codes):
    index={v:i for i,v in enumerate(codes)}
    out=np.zeros((len(sets),len(codes)),bool)
    for i,row in enumerate(sets):
        out[i,[index[s] for s in row]]=True
    return out

def asof(members):
    # Always lag one full local session, including special changes. No backfill.
    return np.vstack((np.zeros_like(members[:1]),members[:-1]))

def china(src,dates):
    def read(k):
        frame=pd.read_csv(src/(k+'.txt'),sep='\t',header=None)
        return intervals(dates,((s[2:]+'.'+s[:2],a,b) for s,a,b in frame.itertuples(index=False,name=None)),True)
    a,b,w=map(read,['csi300','csi500','csi800'])
    # Vendor backfills both code changes under their current identifier.
    aliases={'000022.SZ':'001872.SZ','300114.SZ':'302132.SZ'}
    for series in (a,b,w):
        for t,names in enumerate(series):
            series[t]={aliases.get(k,k) for k in names}
    rows=[]
    for i,(x,y,s) in enumerate(zip(a,b,w)):
        alt=x|y
        if s!=alt:
            rows.append(dict(date=dates[i],direct=len(s),union=len(alt),
                        direct_only=sorted(s-alt),union_only=sorted(alt-s),used_union=len(s)<800))
        if len(s)<800:
            assert len(alt)==800 and len(x)==300 and len(y)==500 and x.isdisjoint(y)
            w[i]=alt
        assert len(w[i])==800 and len(x)==300 and len(y)==500
    return dict(csi800=w,csi300=a,csi500=b),rows

def america(src,dates):
    f=pd.read_parquet(src/'live/membership_intervals.parquet')
    sp=intervals(dates,f[['ticker','start','end']].itertuples(index=False,name=None),False)
    assert all(500<=len(s)<=510 for s in sp)
    dj=dow(dates)
    assert all(s<=u for s,u in zip(dj,sp))
    return dict(sp500=sp,dow30=dj),[]

def quotes(src,cn,calendar,codes,clean,stock):
    shape=len(calendar),len(codes)
    if cn:
        f=pd.read_parquet(clean,filters=[('code','in',codes.tolist())])
        f=f.rename(columns={'trade_date':'date','code':'ticker','vol':'volume'})
    else:
        f=pd.read_parquet(src/'live/prices.parquet',filters=[('date','>=',pd.Timestamp('2010-01-01'))])
        f=f[f.ticker.isin(codes)&f.date.isin(pd.to_datetime(calendar))]
    assert not f.duplicated(['ticker','date']).any()
    row=pd.DatetimeIndex(calendar).get_indexer(f.date)
    col=pd.Index(codes).get_indexer(f.ticker)
    assert row.min()>=0 and col.min()>=0
    def mat(k):
        a=np.full(shape,np.nan,'f')
        a[row,col]=f[k].to_numpy('f')
        return a
    op,cl,hi,lo,vol=map(mat,('open','close','high','low','volume'))
    factor=mat('adj_factor') if cn else mat('adj_close')/np.where(cl>0,cl,np.nan)
    factor[~(factor>0)]=np.nan
    amount=mat('amount') if cn else cl*vol
    terminal=np.zeros(shape,bool)
    flags=np.zeros(shape,bool)
    if cn:
        flags=mat('is_suspended')==1
        sb=pd.read_parquet(stock)
        for x in sb.dropna(subset=['delist_date']).itertuples():
            if x.ts_code not in codes:
                continue
            u=calendar.searchsorted(str(pd.Timestamp(str(x.delist_date).split('.')[0]).date()))
            if 0<u<len(calendar):
                j=codes.searchsorted(x.ts_code)
                terminal[u,j]=True
                factor[u:,j]=np.nan
        limits=(mat('up_limit'),mat('down_limit'),mat('missing_limit')!=0)
    else:
        halts=pd.read_csv(src/'live/no_trade_days.csv')
        for x in halts.itertuples():
            if x.ticker in codes and x.date in calendar:
                flags[calendar.searchsorted(x.date),codes.searchsorted(x.ticker)]=True
        # Some providers carry stale bars with positive volume during these closures.
        for key,start,end in [('SIVB','2023-03-10','2023-03-28'),('SBNY','2023-03-13','2023-03-28'),
                              ('FRC','2023-05-01','2023-05-03')]:
            flags[(calendar>=start)&(calendar<end),codes.searchsorted(key)]=True
        limits=None
    adjusted=[np.where(p>0,p*factor,np.nan) for p in (op,hi,lo,cl)]
    if not cn:
        # The pre-merger issuer, not the successor using the same trading symbol.
        j=list(codes).index('JCI-201609')
        hist=pd.read_csv(src/'jci.csv',header=None).drop_duplicates(1).set_index(1)
        hist=hist.reindex(calendar).loc[:'2016-09-02']
        base=adjusted[3][:len(hist),j]
        ratio=base/hist[5].values
        assert len(hist)==1680 and np.isfinite(ratio).all()
        assert abs(pd.Series(base,index=hist.index).pct_change()-hist[5].pct_change()).max()<.01
        t=np.flatnonzero(~np.isfinite(adjusted[0][:len(hist),j]))
        for k in range(3):
            adjusted[k][t,j]=hist[2+k].values[t]*ratio[t]
        vol[t,j]=hist[6].values[t]
        amount[t,j]=hist[5].values[t]*vol[t,j]
    return adjusted,vol,amount,flags,terminal,limits,op,cl

def rolling(x,window,func='mean'):
    z=pd.DataFrame(x).rolling(window,min_periods=max(2,window//2))
    return getattr(z,func)().to_numpy(dtype='f')

def features(prices,amount,observed):
    op,hi,lo,cl=prices
    def ret(n,x):
        y=np.full_like(cl,np.nan)
        y[n:]=x[n:]/cl[:-n]-1
        return y
    r=ret(1,cl)
    v=rolling(r,20,'std')
    ma=rolling(amount,20)
    cross=rolling(r*amount,20)-rolling(r,20)*ma
    def fields():
        for n in (1,3,5,10,20,60):
            yield ret(n,cl)
        yield ret(1,op)
        yield cl/op-1
        yield (hi-lo)/cl
        yield rolling(r,5,'std')
        yield v
        yield rolling(r,60,'std')
        yield rolling(r,5,'std')/(v+1e-5)
        yield np.sqrt(rolling(np.minimum(r,0)**2,20))
        yield np.log1p(amount)
        yield np.log((rolling(amount,5)+1)/(ma+1))
        yield np.log1p(rolling(np.abs(r)/(amount+1),20)*1e6)
        yield (cl-lo)/np.where(hi>lo,hi-lo,np.nan)
        yield np.clip(cross/(v*rolling(amount,20,'std')+1e-10),-1,1)
        yield cl/rolling(hi,20,'max')-1
        yield cl/rolling(lo,20,'min')-1
        yield rolling(np.maximum(r,0),14)/(rolling(np.abs(r),14)+1e-6)
    out=np.zeros((*cl.shape,22),'f')
    for i,f in enumerate(fields()):
        # Historical cross-section only. Never rank over the future lifetime union.
        x=np.where(observed & np.isfinite(f),f,np.nan)
        for start in range(0,len(x),256):
            p=x[start:start+256]
            valid=np.isfinite(p).sum(1)>9
            if not valid.any():
                continue
            a=p[valid]
            lo1,hi1=np.nanpercentile(a,[1,99],axis=1,keepdims=True)
            a=np.clip(a,lo1,hi1)
            z=(a-np.nanmean(a,axis=1,keepdims=True))/np.nanstd(a,axis=1,keepdims=True).clip(min=1e-8)
            out[start:start+256,:,i][valid]=np.nan_to_num(z).clip(-3,3)
    assert i==21 and np.isfinite(out).all()
    return out,np.nan_to_num(v,nan=.03).clip(.01,.08)**2

def save_panel(out,arrays):
    for k,v in arrays.items():
        np.save(out/(k+'.npy'),v,allow_pickle=False)

def build(src,out,old,clean,stock,cn):
    name='csi800' if cn else 'sp500'
    folder=out/name
    folder.mkdir(parents=True,exist_ok=True)
    dates=np.load(old/('cn' if cn else 'us_equities')/'dates.npy')
    hist,repairs=(china if cn else america)(src,dates)
    codes=np.array(sorted(set().union(*(s for h in hist.values() for s in h))))
    member={k:member_panel(v,codes) for k,v in hist.items()}
    raw=member[name]
    lag=asof(raw)
    prices,volume,amount,flags,terminal,limits,op,cl=quotes(src,cn,dates,codes,clean,stock)
    bars=np.stack([*prices,volume],axis=-1)
    for x in prices:
        x[flags]=np.nan
    amount[flags | ~(amount>0)]=np.nan
    # Retain close-only archive rows even when no volume or open was published.
    close_ok=np.isfinite(prices[3])&(~np.isfinite(volume)|(volume>0))
    open_ok=close_ok & np.isfinite(prices[0]) & (volume>0)
    assert (raw & close_ok).any(0).all()
    y,x=np.where(raw&~open_ok)
    gaps=pd.DataFrame(dict(date=dates[y],code=codes[x],close_available=close_ok[y,x],blocked=flags[y,x]))
    gaps.to_csv(folder/'open_gaps.csv',index=False)
    stats=dict(start=dates[0],end=dates[-1],sessions=len(dates),codes=len(codes),
               members=int(raw.sum()),missing_open=len(gaps),missing_close=int((raw&~close_ok).sum()),
               repairs=sum(e['used_union'] for e in repairs),disagreements=len(repairs),
               delist_dates=int(terminal.sum()),no_longer_in_last_roster=int((raw.any(0)&~raw[-1]).sum()),
               min_width=int(raw.sum(1).min()),max_width=int(raw.sum(1).max()))
    print(name,stats,flush=True)
    (folder/'reconciliation.json').write_text(json.dumps(repairs))
    (folder/'coverage.json').write_text(json.dumps(stats,indent=2))
    save_panel(folder,dict(dates=dates,codes=codes,ohlcv=bars,terminal=terminal,**member))
    X,risk=features(prices,amount,lag&close_ok)
    med=pd.DataFrame(amount).rolling(20,min_periods=5).median().values
    # Store all names, with unquoted members ranked last and no future eligibility test.
    width=lag.sum(1).max()
    order=np.argsort(-np.where(lag,np.nan_to_num(med,nan=-1.),-np.inf),axis=1,kind='stable')[:,:width]
    order[np.arange(width)>=lag.sum(1)[:,None]]=-1
    save_panel(folder,dict(X=X,risk=risk,ranked=order.astype('i')))
    for nm,p,ok,rawprice in [('open',prices[0],open_ok,op),('close',prices[3],close_ok,cl)]:
        allowed=np.stack([ok,ok],2)
        if cn:
            up,down,unknown=limits
            allowed[:,:,0]&=(rawprice<up-1.e-5)&~unknown
            allowed[:,:,1]&=(rawprice>down+1.e-5)&~unknown
        save_panel(folder,{nm+'_allowed':allowed,nm+'_quote':np.where(ok,p,np.nan)})

def sha(p):
    with open(p,'rb') as f:
        h=hashlib.sha256()
        for buf in iter(lambda:f.read(1<<20),b''):
            h.update(buf)
        return h.hexdigest()

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for k in ['src','out','old','clean','stock']:
        parser.add_argument('--'+k,type=Path,required=True)
    parser.add_argument('--market',choices=['cn','us','both'],default='both')
    a=parser.parse_args()
    for rel,expected in json.loads((a.src/'INDEX_SOURCES.json').read_text()).items():
        f={'cn.parquet':a.clean,'stock_basic.parquet':a.stock}.get(rel,a.src/rel)
        if sha(f)!=expected:
            raise RuntimeError('Mismatched input '+rel)
    for cn in (False,True):
        if a.market in ('both','cn' if cn else 'us'):
            build(a.src,a.out,a.old,a.clean,a.stock,cn)
