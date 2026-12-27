"""Replay schedules, build continuous OOF books, report paired capacity interactions."""
import json, sys
import index_protocol as idx
from markets import INDEX,KIND
from pathlib import Path
import numpy as np
import pandas as pd
from matrix import SEEDS,YEARS,STEPS,V5,SCALE,annual
from markets import NAMES,SIZES,BASE,ARCH,BATCH,DRAWS,Job,jobs,load,tables,schedule
from pooled import books,clock_index
from score import folds,market,standard,plain,book,COST
from report import metrics,intervals

TAGS=tuple('s'+str(n) for n in STEPS)+('clock',)
BOOKS=idx.INDEX_BOOKS if INDEX else (*NAMES,'hs300')

def verify(root,seed,job,year,panels):
    folder=root/str(seed)/job.key/str(year)
    record=json.loads((folder/'record.json').read_text())
    assert (record['cell'],record['year'],record['seed'])==(job.key,year,seed)
    assert record['targets']==books(job) and set(record['points'])==set(TAGS)
    expected=schedule(job,panels,seed,year)
    ref=root/'timing'/str(record['shard'])/str(seed)/f'{year}.json'
    assert json.loads(ref.read_text())['cap']==record['cap']
    with np.load(folder/'audit.npz') as z:
        for name,x in zip(('src','batch','cols'),expected):
            np.testing.assert_array_equal(z[name],x)
        t=z['seconds']
        assert len(t)==len(z['losses'])==STEPS[-1] and np.isfinite(z['losses']).all()
        assert np.isfinite(t).all() and t[0]>0 and (np.diff(t)>0).all()
        for tag,info in record['points'].items():
            count=clock_index(t,record['cap']) if tag=='clock' else int(tag[1:])
            assert info['steps']==count and t[count-1]==info['seconds']
            assert info['mix']==np.bincount(expected[0][:count],minlength=len(NAMES)).tolist()
    # Count actual market-days and identifiers separately from repeated examples.
    src,days,cols=expected
    for i in job.sources:
        ix=np.flatnonzero(src==i)
        ids=panels[i]['ranked'][days[ix,:,None],cols[ix] if cols.ndim==3 else cols[ix,None,:]]
        assert ids.min()>=0
        for tag,pt in record['points'].items():
            end=np.searchsorted(ix,pt['steps'])
            pt.setdefault('coverage',{})[NAMES[i]+'_assets']=int(np.count_nonzero(np.bincount(ids[:end].ravel())))
            pt['coverage'][NAMES[i]+'_days']=len(np.unique(days[ix[:end]]))
    return record

def test_panel(root,name):
    if INDEX:
        return idx.panel(root,name,KIND)
    i=idx.owner(name) if INDEX else (NAMES.index(name) if name!='hs300' else 0)
    a=load(root,i,'dates pool pnl risk execution y mask')
    if name=='hs300':
        h=load(root,0,'hs300 hs300_y hs300_mask')
        a.update(pool=h['hs300'],y=h['hs300_y'][...,None],mask=h['hs300_mask'][...,None])
    return a

def score_target(root,seed,name,a,records):
    splits,days=folds(a['dates'])
    setup=idx.make_market if INDEX else market
    evaluate=idx.evaluate if INDEX else book
    tm=setup(a,days)
    stress=setup(a,days,True) if INDEX else None
    vm={y:setup(a,v) for y,(_,v,_) in splits.items()}
    daily={'dates':a['dates'][days]}
    stats=[]
    y=a['y'][days,:,0].astype(float)
    m=a['mask'][days,:,0]
    for job in jobs():
        if name not in books(job):
            continue
        values={year:{} for year in YEARS}
        paths={}
        for tag in TAGS:
            # The finetuning contrast is defined only after the full target segment.
            if job.mode=='adapt' and tag!='s2048':
                continue
            z=np.full(a['pool'].shape,np.nan,'f')
            for year in job.years:
                folder=root/str(seed)/job.key/str(year)
                t=annual(a['dates'],year)
                p=np.load(folder/(tag+'_'+name+'.npy'))
                assert p.shape==z[t].shape and np.isfinite(p).all()
                z[t]=p
            mu=z[days].astype(float) if INDEX else SCALE*standard(z[days].astype(float))
            daily[job.key+'/'+tag]=evaluate(tm,mu,y,m)
            if INDEX and tag=='s2048':
                daily[job.key+'/zero_recovery']=evaluate(stress,mu,y,m)
            paths[tag]=mu
            for year,(_,val,tt) in splits.items():
                assert val[-1]+2<tt[0]
                val_mu=SCALE*standard(z[val].astype(float))
                assert np.isfinite(val_mu).all()
                u=evaluate(vm[year],z[val]) if INDEX else plain(vm[year],val_mu,COST)[0]
                assert np.isfinite(u)
                values[year][tag]=u
                rec=records[job.key,year]
                pt=rec['points'][tag]
                stats.append(dict(seed=seed,market=name,year=year,cell=job.key,arch=job.arch,
                    mode=job.mode,size=job.size,budget=tag,params=rec['params'],validation=u,
                    steps=pt['steps'],seconds=pt['seconds'],examples=pt['steps']*BATCH*DRAWS,
                    **dict(zip(NAMES,pt['mix'])),**pt.get('coverage',{}),**pt['geometry'][name],**pt['gradient'].get(name,{})))
        if job.mode!='adapt':
            selected={year:max(TAGS[:-1],key=values[year].get) for year in YEARS}
            mu=np.concatenate([paths[selected[year]][np.searchsorted(days,splits[year][2])] for year in YEARS])
            daily[job.key+'/selected']=evaluate(tm,mu,y,m)
            for row in stats[-len(TAGS)*len(YEARS):]:
                row['selected']=row['budget']==selected[row['year']]
    np.savez_compressed(root/str(seed)/(name+'.npz'),**daily)
    pd.DataFrame(stats).to_csv(root/str(seed)/(name+'.csv'),index=False)

def worker(root,slot):
    seed=SEEDS[slot]
    panels=tables(V5)
    records={(j.key,y):verify(root,seed,j,y,panels) for j in jobs() for y in j.years}
    for name in BOOKS:
        score_target(root,seed,name,test_panel(V5,name),records)

def comparisons(name):
    i=idx.owner(name) if INDEX else (NAMES.index(name) if name!='hs300' else 0)
    def key(mode,size=0,targets=(i,)):
        return lambda arch: Job(arch,mode,targets,size).key
    base=key('width',BASE[i])
    small=key('width',SIZES[i][0])
    all3=key('pool',targets=(0,1,2))
    effects={'breadth':(base,small),'thin_control':(base,key('thin',SIZES[i][0])),
             'wider':(key('width',SIZES[i][-1]),base),'joint':(all3,base),
             'adapt':(key('adapt'),base),'adapt_minus_joint':(key('adapt'),all3)}
    if i<2:
        pair=key('pool',targets=(0,1))
        effects.update(pair=(pair,base),add_etf=(all3,pair))
    if i==0:
        effects['3200_vs_800']=(key('deep',3200),key('deep',800))
        effects['1600_vs_800']=(key('deep',1600),key('deep',800))
    if INDEX:
        base=key('width')
        pair=key('pool',targets=(0,1))
        effects={'breadth':(base,small),'joint':(pair,base),'adapt':(key('adapt'),base),
                 'adapt_minus_joint':(key('adapt'),pair)}
    for label,(a,b) in effects.items():
        for tag in (('s2048',) if label.startswith('adapt') else (*TAGS,'selected')):
            for big,small_arch in [('4x512','1x64'),('2x512','2x128'),('4x512','2x512'),('4x512r','4x512')]:
                primary=big=='4x512' and small_arch=='1x64' and tag=='s2048' and label in ('joint','breadth','adapt')
                ids=[f(arch)+'/'+tag for arch in (big,small_arch) for f in (a,b)]
                yield dict(effect=label,budget=tag,big=big,small=small_arch,primary=primary),ids

def infer(name,values,dates,reps=5000):
    # Daily series after averaging matched seed differences. Never treat seeds as trading days.
    meta=[]
    series=[]
    years=dates.astype('datetime64[Y]').astype(int)+1970
    for row,keys in comparisons(name):
        a,b,c,d=[values[k] for k in keys]
        diff=(a-b)-(c-d)
        row.update(big_gain=(a-b).mean(),small_gain=(c-d).mean(),big_level=a.mean(),small_level=c.mean(),
                   interaction=diff.mean(),positive_seeds=int((diff.mean(1)>0).sum()),
                   positive_years=sum(diff[:,years==y].mean()>0 for y in YEARS))
        meta.append(row)
        series.append(diff.mean(0))
    df=pd.DataFrame(meta)
    x=np.asarray(series).T
    for block in (10,20,60):
        lo,hi,sl,sh=intervals(x,df.primary.values,block,reps)
        for col,v in zip(('lo','hi','family_lo','family_hi'),(lo,hi,sl,sh)):
            df[col+str(block)]=v
    return df

def collect(root,reps=5000):
    report=['# 横截面、联合训练与模型容量','',
            '效用单位为 bp/日。括号为同一评估市场三项主交互的 20 日分块同时区间。评估股票池之间没有做统一多重校正。','',
            '|评估池|实验|大模型绝对增益|小模型绝对增益|交互与区间|正向年份|',
            '|---|---|---:|---:|---:|---:|']
    rows,annual_rows,geometry,ci=[],[],[],[]
    for name in BOOKS:
        data={}
        for seed in SEEDS:
            folder=root/str(seed)
            geometry.append(pd.read_csv(folder/(name+'.csv')))
            with np.load(folder/(name+'.npz')) as arc:
                if seed==SEEDS[0]:
                    dates=arc['dates']
                np.testing.assert_array_equal(arc['dates'],dates)
                for key in arc.files:
                    if key=='dates':
                        continue
                    v=arc[key]
                    assert v.shape==(len(dates),5) and np.isfinite(v).all()
                    data.setdefault(key,[]).append(v[:,0])
                    cell,budget=key.split('/')
                    fields=dict(market=name,seed=seed,cell=cell,budget=budget)
                    rows.append(dict(**fields,**metrics(v)))
                    for y in YEARS:
                        annual_rows.append(dict(**fields,year=y,**metrics(v[np.char.startswith(dates,str(y))])))
        assert all(len(v)==len(SEEDS) for v in data.values())
        frame=infer(name,{k:np.array(v) for k,v in data.items()},dates,reps)
        frame['market']=name
        ci.append(frame)
        for r in frame[frame.primary].itertuples():
            report.append(f'|{name}|{r.effect}|{r.big_gain:+.3f}|{r.small_gain:+.3f}|{r.interaction:+.3f} [{r.family_lo20:+.3f}, {r.family_hi20:+.3f}]|{r.positive_years}/4|')
    report+=['','主比较为 4×512 对 1×64、2048 次等更新。交互为正可能来自小模型变差。需核查大模型绝对增益、等时、随机缩池与分年结果。适配仅报告 1024+1024 步。沪深300为延迟月报代理池。美股与 ETF 含名单偏差。','',
        '[交互](contrasts.csv) · [按年](yearly.csv) · [模型表现](summary.csv) · [梯度和秩](geometry.csv)']
    if INDEX:
        report[0]+=' · '+KIND
        report[-3]='主比较为 4×512 对 1×64，2048 次等更新。中证800和标普500为主池，沪深300、中证500、道指30、中证1000及标普1000仅作迁移诊断。标普1000缺失历史行情，结论只适用于可观测子集。核查大模型绝对增益、等时和分年结果。适配为 1024+1024 步。zero_recovery 为退出零回收压力测试。成员由历史档案重建，收盘成交为代理，详见 INDICES.md。'
    pd.concat(ci).to_csv(root/'contrasts.csv',index=False)
    pd.concat(geometry).to_csv(root/'geometry.csv',index=False)
    df=pd.DataFrame(rows)
    df.to_csv(root/'seeds.csv',index=False)
    df.drop(columns='seed').groupby(['market','cell','budget']).mean().reset_index().to_csv(root/'summary.csv',index=False)
    pd.DataFrame(annual_rows).to_csv(root/'yearly.csv',index=False)
    (root/'REPORT.md').write_text('\n'.join(report)+'\n')

if __name__=='__main__':
    target=Path(sys.argv[1])
    if len(sys.argv)>2:
        worker(target,int(sys.argv[2]))
    else:
        collect(target)
