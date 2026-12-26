"""Validate every fold, then evaluate fixed budgets and a past-only step selector."""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from matrix import (BATCH,SEEDS,YEARS,STEPS,TAGS,SCALE,COST,EPOCHS,Spec,
                    annual,grid,split,panel,choose_days,input_count,stream,train_days)
from evaluate import market,standard,book,choose,readouts,plain
from training import clock_index,pass_boundary

def check(a,c,seed,year,folder,limits):
    rec=json.loads((folder/'record.json').read_text())
    assert (rec['cell'],rec['seed'],rec['year'])==(c.key,seed,year)
    if 'shard' in rec:
        refpath=folder.parents[2]/'timing'/str(rec['shard'])/str(seed)/f'{year}.json'
        ref=json.loads(refpath.read_text())
        assert (ref['seed'],ref['year'],ref['shard'])==(seed,year,rec['shard'])
        limits[year]=ref['cap']
    elif c==Spec():
        limits[year]=rec['cap']
    assert rec['cap']==limits[year] and set(rec['points'])==set(TAGS)
    days=choose_days(a['dates'],a['state'],year,c,seed)
    pred=annual(a['dates'],year)
    with np.load(folder/'audit.npz') as arc:
        np.testing.assert_array_equal(arc['eligible'],days)
        np.testing.assert_array_equal(arc['pred'],pred)
        batch=arc['batches']
        np.testing.assert_array_equal(batch,stream(days,seed))
        probe=arc['probe']
        np.testing.assert_array_equal(probe.ravel(),train_days(a['dates'],year,'all')[-32:])
        assert max(batch.max(),probe.max())+21<pred.min()
        times=arc['seconds']
        assert len(times)==len(arc['losses'])==STEPS[-1]
        assert np.isfinite(arc['losses']).all() and np.isfinite(times).all() and (np.diff(times)>0).all()
        if c==Spec():
            assert times[255]==rec['cap']
        q,r=pass_boundary(len(days))
        assert rec['n']==len(days) and (rec['partial_time']>0)==bool(r)
        np.testing.assert_array_equal(np.sort(batch.ravel()[:len(days)*EPOCHS]),np.repeat(days,EPOCHS))
        counts={f's{i}':i*BATCH for i in STEPS}
        counts.update(clock=clock_index(times,rec['cap'])*BATCH,pass8=len(days)*EPOCHS)
        for tag,b in rec['points'].items():
            n=counts[tag]
            seen=np.unique(batch.ravel()[:n])
            assert b['draws']==n==counts[b['file']] and b['steps']==(n+BATCH-1)//BATCH
            assert b['input_days']==input_count(seen) and b['unique']==len(seen)
            target=times[q-1]+rec['partial_time'] if tag=='pass8' else times[b['steps']-1]
            assert b['seconds']==target
            if tag=='clock':
                assert b['seconds']<=limits[year]
    return rec

def geometry(rec,c,tag):
    info=rec['points'][tag]
    g=info['geometry']
    return dict(seed=rec['seed'],cell=c.key,year=rec['year'],budget=tag,
        arch=c.arch,n=c.n,sampler=c.sampler,k=c.k,eligible=rec['n'],
        params=rec['params'],cap=rec['cap'],peak_GiB=rec['peak']/2**30,
        passes=info['draws']/rec['n'],coverage=info['unique']/rec['n'],
        **{k:v for k,v in info.items() if k not in ('file','geometry','gradient')},
        **info['gradient'],**{f'layer{i+1}':v['rank'] for i,v in enumerate(g[:-1])},
        **{'hidden_'+k:v for k,v in g[-2].items()},**{'head_'+k:v for k,v in g[-1].items()})

def load(a,c,folder,records,tag):
    k=c.k if c.blend else 1
    z=np.full((*a['pool'].shape,k),np.nan,'f')
    for year in c.years:
        days=annual(a['dates'],year)
        name=records[year]['points'][tag]['file']
        scores=np.load(folder/str(year)/f'{name}.npy')
        assert scores.shape==(len(days),z.shape[1],k) and np.isfinite(scores).all()
        z[days]=scores
    return z

def folds(dates):
    result={year:split(dates,year) for year in YEARS}
    for y,(tr,v,t) in result.items():
        assert tr[-1]+2<v[0] and v[-1]+2<t[0] and t[-1]+2<len(dates)
        np.testing.assert_array_equal(t,annual(dates,y))
    days=np.concatenate([t for _,_,t in result.values()])
    assert (np.diff(days)==1).all()
    return result,days

def best(validation):
    # Stable tie-break, step count increasing. Never include clock or pass8.
    keys=[f's{i}' for i in STEPS]
    values=np.asarray([validation[t] for t in keys])
    assert np.isfinite(values).all()
    return keys[int(np.argmax(values))]

def paths(a,c,folder,records,splits,vm,tm,days):
    y,ok=a['y'][...,0],a['mask'][...,0]
    daily,history={},[]
    validation={year:{} for year in YEARS}
    h1={year:{} for year in YEARS}
    def evaluate(parts):
        scores=np.concatenate(parts)
        assert np.isfinite(scores).all()
        return book(tm,scores,y[days].astype(float),ok[days])
    for tag in TAGS:
        z=load(a,c,folder,records,tag)
        blend=[]
        for year,(tr,v,t) in splits.items():
            # Selection depends solely on forecasts and realized returns before this test year.
            val=SCALE*standard(z[v,:,0].astype(float))
            assert np.isfinite(val).all()
            u=plain(vm[year],val,COST)[0]
            validation[year][tag]=u
            h1[year][tag]=SCALE*standard(z[t,:,0].astype(float))
            log=dict(cell=c.key,budget=tag,year=year,val_h1=u)
            if c.blend:
                assert np.isfinite(z[tr]).all()
                w,alpha,scores=choose(z[tr],y[tr],ok[tr],z[v],vm[year])
                np.testing.assert_allclose(scores[0],u,atol=1.e-8)
                blend.append(readouts(z[t],w,alpha)['blend'])
                log.update(alpha=alpha,weights=w.tolist(),val_grid=scores)
            history.append(log)
        daily[f'{c.key}/{tag}/h1']=evaluate([h1[y][tag] for y in YEARS])
        if c.blend:
            daily[f'{c.key}/{tag}/blend']=evaluate(blend)
    selected={year:best(validation[year]) for year in YEARS}
    daily[f'{c.key}/selected/h1']=evaluate([h1[y][selected[y]] for y in YEARS])
    for row in history:
        row['selected']=row['budget']==selected[row['year']]
    return daily,history

def worker(root,slot):
    a=panel('dates pool risk execution pnl y mask state')
    seed=SEEDS[slot]
    folder=root/str(seed)
    splits,days=folds(a['dates'])
    tm=market(a,days)
    vm={y:market(a,v) for y,(_,v,_) in splits.items()}
    daily=dict(dates=a['dates'][days])
    history,rows,limits=[],[],{}
    for c in grid():
        records={year:check(a,c,seed,year,folder/c.key/str(year),limits) for year in c.years}
        rows.extend(geometry(records[y],c,tag) for y in YEARS for tag in TAGS)
        data,log=paths(a,c,folder/c.key,records,splits,vm,tm,days)
        daily.update(data)
        history.extend(log)
        print('evaluated',seed,c.key,flush=True)
    np.savez_compressed(folder/'daily.npz',**daily)
    pd.DataFrame(rows).to_csv(folder/'geometry.csv',index=False)
    (folder/'selection.json').write_text(json.dumps(history,allow_nan=False))

if __name__=='__main__':
    worker(Path(sys.argv[1]),int(sys.argv[2]))
