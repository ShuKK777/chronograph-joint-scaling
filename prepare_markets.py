"""Offline builder from an audited V5 snapshot. Never runs on the training nodes."""
import argparse, hashlib, json, shutil
from pathlib import Path
import numpy as np
import pandas as pd

MARKETS = {'cn':(800,3200), 'us_equities':(500,700), 'us_etf':(80,100)}
FIRST=80
H = [1,5,10,20,2,3,4,6,7,8,9,11,12,14,16,18]
BANDS = [(start,start+h) for h in (1,2,4,8) for start in (1,3,6,12)]
HALF = [0.5,1,2,4]
VOL = [2,3,4,5,6,7,8,9,10,11,12,13,14,16,18,20]
NAMES = ([f'return_{h}' for h in H]+[f'band_{a}_{b}' for a,b in BANDS]+
         [f'weighted_{h}_{l}' for h in (5,10,15,20) for l in HALF]+
         [f'neg_downside_{h}' for h in VOL])

def bank(path):
    # [...,21] adjusted opens of the SAME stock from t+1 through t+21.
    ok = np.isfinite(path) & (path>0)
    p = np.where(ok,path,1.)
    y,m = [],[]
    for a,b in [(0,h) for h in H]+BANDS:
        y.append(p[...,b]/p[...,a]-1)
        m.append(ok[...,a]&ok[...,b])
    daily = p[...,1:]/p[...,:-1]-1
    valid = np.logical_and.accumulate(ok,axis=-1)
    for h in (5,10,15,20):
        for l in HALF:
            weights = 2.**(-np.arange(h)/l)
            y.append(daily[...,:h]@(weights/weights.sum()))
            m.append(valid[...,h])
    down = np.cumsum(np.minimum(0,daily)**2,axis=-1)
    for h in VOL:
        y.append(-np.sqrt(down[...,h-1]/h))
        m.append(valid[...,h])
    mask = np.stack(m,-1)
    return np.where(mask,np.stack(y,-1),0).astype('f'),mask


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):
            h.update(b)
    return h.hexdigest()

def snapshots(paths,codes,dates):
    x=pd.concat(pd.read_parquet(p) for p in paths)
    assert set(x.index_code)=={'000300.SH'}
    table=[]
    stamps=[]
    for stamp,g in x.groupby('trade_date'):
        ids=pd.Index(codes).get_indexer(sorted(g.con_code))
        assert len(set(ids))==len(ids)==300 and ids.min()>=0
        stamps.append(pd.Timestamp(str(stamp)))
        table.append(ids)
    d=dates.astype('datetime64[D]')
    label=pd.DatetimeIndex(stamps).values.astype('datetime64[D]')
    # No backfill. One full calendar month of reporting lag as a proxy only.
    ix=label.searchsorted(d-np.timedelta64(31,'D'),side='right')-1
    ok=d>=np.datetime64('2022-01-01')
    assert (ix[ok]>=0).all() and ((d[ok]-label[ix[ok]])<=np.timedelta64(80,'D')).all()
    out=np.asarray(table,'i')[ix.clip(min=0)]
    out[ix<0]=-1
    return out,np.where(ix>=0,label[ix.clip(min=0)],np.datetime64('NaT'))

def h1(op,ids):
    t=np.arange(len(ids)-2)[:,None]
    a,b=op[t+1,ids[:-2]],op[t+2,ids[:-2]]
    ok=(a>0)&(b>0)&(ids[:-2]>=0)
    y=np.zeros(ids.shape,'f')
    m=np.zeros(ids.shape,bool)
    y[:-2]=np.where(ok,b/np.where(ok,a,1)-1,0)
    m[:-2]=ok
    return y,m

def build(name,root,clean,stock,index,out,hashes):
    src=root/name
    dest=out/name
    dest.mkdir(exist_ok=True)
    width,limit=MARKETS[name]
    def verify(p):
        assert digest(p)==hashes['./'+p.relative_to(root).as_posix()],p.name
    verify(src/'meta.json')
    meta=json.loads((src/'meta.json').read_text())
    raw=clean/(name+'.parquet')
    assert digest(raw) in meta['sha256'].values()
    for k in 'X dates pool risk execution pnl y mask state codes'.split():
        p=src/(k+'.npy')
        verify(p)
        if k!='codes' and name!='cn':
            shutil.copyfile(p,dest/p.name)
    dates,codes,pool=[np.load(src/(k+'.npy')) for k in ('dates','codes','pool')]
    df=pd.read_parquet(raw,columns='trade_date code open close adj_factor is_suspended vol list_days amount'.split())
    i=pd.Index(dates.astype('datetime64[ns]')).get_indexer(df.trade_date)
    j=pd.Index(codes).get_indexer(df.code.astype(str))
    assert i.min()>=0 and j.min()>=0
    def mat(k,fill=np.nan):
        x=np.full((len(dates),len(codes)),fill,'f')
        x[i,j]=df[k].to_numpy('f')
        return x
    fac=mat('adj_factor')
    fac[fac<=0]=np.nan
    fac[mat('is_suspended',1).astype(bool)]=np.nan
    op=mat('open')*fac
    elig=(mat('close')*fac>0)&(mat('vol',0)>0)&(mat('list_days')>=60)
    amount=mat('amount',0)
    del df,i,j
    liq=pd.DataFrame(np.where(elig,amount,np.nan)).rolling(20,min_periods=5).median().values
    liq[~elig | ~(liq>0)]=-np.inf
    counts=np.isfinite(liq).sum(1)
    ids=np.argsort(-liq,axis=1,kind='stable')[:,:limit].astype('i')
    ids[np.arange(limit)>=counts[:,None]]=-1
    assert counts[FIRST:].min()>=(limit if name!='cn' else 1200)
    np.testing.assert_array_equal(np.sort(ids[FIRST:,:width],1),pool[FIRST:])
    if name=='cn':
        assert digest(stock) in meta['sha256'].values()
        for row in pd.read_parquet(stock).dropna(subset=['delist_date']).itertuples():
            symbol=getattr(row,'ts_code',getattr(row,'code',None))
            col=codes.searchsorted(symbol)
            pos=dates.searchsorted(str(pd.Timestamp(str(row.delist_date).split('.')[0]).date()))
            if col<len(codes) and codes[col]==symbol:
                op[pos:,col]=np.nan
        csi,stamp=snapshots(sorted(index.glob('000300.SH_*.parquet')),codes,dates)
        cy,cm=h1(op,csi)
        for k,a in dict(hs300=csi,hs300_stamp=stamp,hs300_y=cy,hs300_mask=cm).items():
            np.save(dest/(k+'.npy'),a)
    else:
        base=dest/'bank'
        base.mkdir(exist_ok=True)
        y,m=[np.lib.format.open_memmap(base/(k+'.npy'),'w+',dtype=t,shape=(*pool.shape,64))
             for k,t in (('labels','f'),('valid',bool))]
        for start in range(0,len(dates)-21,64):
            days=np.arange(start,min(start+64,len(dates)-21))
            y[days],m[days]=bank(op[days[:,None,None]+np.arange(1,22),pool[days,:,None]])
        y[-21:]=0
        m[-21:]=False
        np.testing.assert_array_equal(y[:-21,:,:4],np.load(src/'y.npy')[:-21])
        np.testing.assert_array_equal(m[:-21,:,:4],np.load(src/'mask.npy')[:-21])
        assert np.isfinite(y).all()
        y.flush()
        m.flush()
    wy,wm=h1(op,ids)
    for k,a in dict(ranked=ids,wide_y=wy,wide_mask=wm).items():
        np.save(dest/(k+'.npy'),a)
    for k,a in zip(('y','mask'),h1(op,pool)):
        np.testing.assert_array_equal(a,np.load(src/(k+'.npy'))[...,0])
    print(name,counts[FIRST:].min(),int((counts>=limit).sum()),dates[np.flatnonzero(counts>=limit)[0]],flush=True)
    return meta['features']

def main():
    arg=argparse.ArgumentParser()
    for key in ('root','clean','stock','index','old','out'):
        arg.add_argument('--'+key,type=Path,required=True)
    a=arg.parse_args()
    a.out.mkdir(parents=True)
    assert digest(a.root/'SHA256SUMS')=='ece1d673d6b8a59a5d94da01e88badfeffcbd631f7b8266481950f07e9f87a92'
    hashes={p:h for h,p in (s.split(maxsplit=1) for s in (a.root/'SHA256SUMS').read_text().splitlines())}
    for row in Path('CN_INPUTS.sha256').read_text().splitlines():
        h,p=row.split()
        assert digest(a.old/p)==h
        (a.out/p).parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(a.old/p,a.out/p)
    features={m:build(m,a.root,a.clean,a.stock,a.index,a.out,hashes) for m in MARKETS}
    common=features['us_etf']
    assert len(common)==22 and common==features['us_equities']==[n for i,n in enumerate(features['cn']) if i not in (16,17,21)]
    (a.out/'features.json').write_text(json.dumps(features,indent=2))
    files=sorted(f.relative_to(a.out) for f in a.out.rglob('*') if f.is_file())
    Path('INPUT_FILES').write_text(''.join(str(f)+'\n' for f in files))
    Path('INPUTS.sha256').write_text(''.join(f'{digest(a.out/f)}  {f}\n' for f in files))
if __name__=='__main__':
    main()
