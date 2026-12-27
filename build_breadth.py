"""Build two auxiliary out-of-sample books. No training or original input writes."""
import argparse
import json
from pathlib import Path
import zipfile
import numpy as np
import pandas as pd
from build_indices import intervals, member_panel, quotes, asof, save_panel, features


def cn_history(path,dates):
    rows=pd.read_csv(path,sep='\t',header=None)
    raw=intervals(dates,((s[2:]+'.'+s[:2],a,b) for s,a,b in rows.itertuples(index=False,name=None)),True)
    aliases={'000022.SZ':'001872.SZ','000043.SZ':'001914.SZ',
             '300114.SZ':'302132.SZ','601313.SH':'601360.SH'}
    history=[{aliases.get(x,x) for x in row} for row in raw]
    assert all(len(x)==1000 for x in history)
    return history


def us_history(path,dates):
    # pitindex frozen event ledger. Start at the later constituent history floor.
    groups=[]
    with zipfile.ZipFile(path) as z:
        prefix='pitindex-master/pitindex/data/'
        def table(key):
            with z.open(prefix+key+'.csv') as f:
                return pd.read_csv(f,keep_default_na=False)
        end=json.loads(z.read(prefix+'build_metadata.json'))['end_date']
        assert dates[0]>='2021-03-26' and dates[-1]==end
        for k in ('sp400','sp600'):
            active=set(table(k+'_seed').ticker)
            events=iter(table(k+'_changes').sort_values('date',kind='stable').itertuples())
            event=next(events,None)
            rows=[]
            for day in dates:
                while event and event.date<=day:
                    assert event.action in ('removed','added')
                    if event.action=='added':
                        active.add(event.ticker)
                    else:
                        active.discard(event.ticker)
                    event=next(events,None)
                rows.append(active.copy())
            assert active==set(table(k+'_current').ticker)
            groups.append(rows)
    return [a|b for a,b in zip(*groups)]


def write_panel(folder,name,dates,codes,raw,prices,volume,amount,flags,terminal,
                limits=None,raw_open=None,raw_close=None):
    folder.mkdir(exist_ok=False,parents=True)
    assert raw.shape==(len(dates),len(codes)) and raw.any(0).all()
    membership=asof(raw)
    bars=np.stack([*prices,volume],axis=-1)
    for x in prices:
        x[flags]=np.nan
    amount[flags|~(amount>0)]=np.nan
    close_ok=(prices[3]>0)&(volume>0)
    open_ok=close_ok&(prices[0]>0)
    # Never require a future print to enter the book. Preserve all raw members
    # even for issuers with no observations in any available vendor archive.
    live=membership & np.logical_or.accumulate(close_ok,axis=0)
    eligible=live.sum(1)
    assert eligible[dates>='2022-01-01'].min()>=50
    stats=dict(start=dates[0],end=dates[-1],sessions=len(dates),codes=len(codes),
               members=int(raw.sum()),missing_open=int((raw&~open_ok).sum()),
               missing_close=int((raw&~close_ok).sum()),delist_dates=int(terminal.sum()),
               without_member_close=int((~(raw&close_ok).any(0)).sum()),
               no_longer_in_last_roster=int((raw.any(0)&~raw[-1]).sum()),
               min_width=int(raw.sum(1).min()),max_width=int(raw.sum(1).max()),
               min_observed_since_2022=int(eligible[dates>='2022-01-01'].min()))
    print(name,stats,flush=True)
    (folder/'coverage.json').write_text(json.dumps(stats,indent=2))
    y,x=np.where(raw&~open_ok)
    pd.DataFrame(dict(date=dates[y],code=codes[x],close_available=close_ok[y,x],
                 blocked=flags[y,x])).to_csv(folder/'open_gaps.csv',index=False)
    save_panel(folder,dict(dates=dates,codes=codes,ohlcv=bars,terminal=terminal,**{name:raw}))
    X,risk=features(prices,amount,membership&close_ok)
    order=np.full((len(dates),raw.sum(1).max()),-1,'i')
    for i,v in enumerate(live):
        order[i,:eligible[i]]=np.flatnonzero(v)
    save_panel(folder,dict(X=X,risk=risk,ranked=order))
    for kind,p,ok,reference in [('open',prices[0],open_ok,raw_open),('close',prices[3],close_ok,raw_close)]:
        allowed=np.stack([ok,ok],2)
        if limits is not None:
            up,down,unknown=limits
            allowed[:,:,0]&=(reference<up-1.e-5)&~unknown
            allowed[:,:,1]&=(reference>down+1.e-5)&~unknown
        save_panel(folder,{kind+'_allowed':allowed,kind+'_quote':np.where(ok,p,np.nan)})


def build_cn(src,old,folder,clean,stock):
    base=old/'csi800'
    all_dates=np.load(base/'dates.npy')
    start=all_dates.searchsorted('2015-05-29')
    dates=all_dates[start:]
    history=cn_history(src/'csi1000.txt',dates)
    codes=np.array(sorted(set.union(*history)))
    raw=member_panel(history,codes)
    # Cross-check actual separation, never change either roster to force it.
    _,a,b=np.intersect1d(codes,np.load(base/'codes.npy'),return_indices=True)
    assert not (raw[:,a]&np.load(base/'csi800.npy')[start:,b]).any()
    prices,volume,amount,flags,terminal,limits,op,cl=quotes(src,True,all_dates,codes,clean,stock)
    write_panel(folder,'csi1000',dates,codes,raw,[p[start:] for p in prices],
                volume[start:],amount[start:],flags[start:],terminal[start:],
                tuple(x[start:] for x in limits),op[start:],cl[start:])


def build_us(src,old,folder):
    dates=np.load(old/'sp500/dates.npy')
    dates=dates[(dates>='2021-03-26')&(dates<='2026-12-21')]
    history=us_history(src/'extra/pit.zip',dates)
    codes=np.array(sorted(set.union(*history)))
    raw=member_panel(history,codes)
    assert 990<=raw.sum(1).min()<=raw.sum(1).max()<=1010
    # Aligned, identity-audited bars. No price splicing across recycled symbols.
    frame=pd.read_parquet(src/'extra/us_bars.parquet')
    assert not frame.duplicated(['date','ticker']).any()
    i=pd.Index(dates).get_indexer(frame.date)
    j=pd.Index(codes).get_indexer(frame.ticker)
    assert i.min()>=0 and j.min()>=0
    def mat(k):
        x=np.full(raw.shape,np.nan,'f')
        x[i,j]=frame[k].to_numpy('f')
        return x
    prices=[mat(k) for k in ('open','high','low','close')]
    write_panel(folder,'sp1000',dates,codes,raw,prices,mat('volume'),mat('amount'),
                np.zeros_like(raw),np.zeros_like(raw))
    frame.groupby(['ticker','source']).size().rename('rows').to_csv(folder/'provenance.csv')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for k in ('src','old','out'):
        parser.add_argument('--'+k,required=True,type=Path)
    for k in ('clean','stock'):
        parser.add_argument('--'+k,type=Path)
    parser.add_argument('--market',choices=['cn','us'],required=True)
    a=parser.parse_args()
    if a.market=='cn':
        build_cn(a.src,a.old,a.out/'csi1000',a.clean,a.stock)
    else:
        build_us(a.src,a.old,a.out/'sp1000')
