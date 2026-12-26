"""Contrast definitions are fixed before fitting. Effects are daily U, in bp."""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
from matrix import SEEDS,YEARS,STEPS,TAGS,SIZES,SAMPLERS,MATCHED,ARCHS,Spec,grid,panel
from score import folds
from report import metrics,intervals

def arm(arch='2x128',n=0,s='recent',k=4,b='s256',m='h1'):
    c=Spec(arch,n,s if n else 'all',k)
    if m=='blend' and (not c.blend or b=='selected'):
        raise ValueError(c)
    return f'{c.key}/{b}/{m}'

def combine(*parts):
    out={}
    for factor,terms in parts:
        for key,weight in terms.items():
            out[key]=out.get(key,0.)+factor*weight
    return {key:v for key,v in out.items() if v}

def delta(x,y):
    return combine((1,x),(-1,y))

def pooled(arch,n,b,k=4):
    return combine(*[(.5,{arm(arch,n,s,k,b):1}) for s in ('recent','spread')])

def contrasts():
    specs={}
    def add(name,terms,primary=False):
        assert name not in specs and abs(sum(terms.values()))<1e-10 and terms
        specs[name]=(primary,terms)
    def diff(name,x,y,primary=False):
        add(name,{x:1,y:-1},primary)
    def gap(n,k=64,m='blend'):
        return {arm(n=n,k=k,s='spread',m=m):1,arm(n=n,k=k,s='recent',m=m):-1}
    for n in SIZES:
        for k in (1,4,64):
            for m in (('h1','blend') if k>1 else ('h1',)):
                for s in ('spread','random','regime','cover','spaced'):
                    base='compact' if s=='spaced' else 'recent'
                    diff(f'A_{s}_minus_{base}_n{n}_k{k}_{m}',arm(n=n,k=k,s=s,m=m),
                         arm(n=n,k=k,s=base,m=m),
                         (k==64 and m=='blend' and s=='spread' and n==1000) or
                         (k==4 and m=='h1' and s=='spaced' and n==1000))
                for s in ('recent','spread'):
                    if n!=700:
                        diff(f'A_n{n}_minus700_{s}_k{k}_{m}',arm(n=n,k=k,s=s,m=m),
                             arm(n=700,k=k,s=s,m=m),n==1000 and k==4 and m=='h1' and s=='recent')
        for s in ('recent','spread'):
            diff(f'A_cover_minus_{s}_n{n}',arm(n=n,s='cover'),arm(n=n,s=s))
    add('A_gap700_minus2000',delta(gap(700),gap(2000)),True)
    for k in (1,4):
        for n in (*SIZES,0):
            for b in (*TAGS,'selected'):
                def p(arch):
                    return pooled(arch,n,b,k)
                for big,small in [('1x256','1x64'),('2x512','2x128'),('4x512','2x512'),
                                  ('4x512r','4x512'),('4x512','1x64')]:
                    add(f'B_{big}_minus_{small}_n{n}_k{k}_{b}',delta(p(big),p(small)))
                if k==4:
                    for arch in ARCHS:
                        add(f'B_joint_minus_pure_{arch}_n{n}_{b}',delta(p(arch),pooled(arch,n,b,1)))
            for arch in ARCHS:
                for b in ('s128','s512','s1024','s2048','selected','clock','pass8'):
                    add(f'C_{b}_minus256_{arch}_n{n}_k{k}',
                        delta(pooled(arch,n,b,k),pooled(arch,n,'s256',k)))
        for big,small in [('4x512','1x64'),('2x512','2x128'),('4x512','2x512')]:
            def effect(n,b):
                return delta(pooled(big,n,b,k),pooled(small,n,b,k))
            def interaction(b):
                return delta(effect(2000,b),effect(1000,b))
            for b in ('s256','s2048','clock','pass8'):
                add(f'AB_{big}_{small}_k{k}_{b}',interaction(b),
                    k==4 and big=='4x512' and small=='1x64' and b in ('s256','s2048'))
            add(f'BC_{big}_{small}_k{k}',delta(effect(2000,'s2048'),effect(2000,'s256')),
                k==4 and small=='1x64')
            add(f'ABC_{big}_{small}_k{k}',delta(interaction('s2048'),interaction('s256')),
                (big,small)==('4x512','1x64'))
        for arch in ARCHS:
            def extra(n):
                return delta(pooled(arch,n,'s2048',k),pooled(arch,n,'s256',k))
            add(f'AC_{arch}_k{k}',delta(extra(2000),extra(1000)),arch=='4x512' and k==4)
    return specs

def keys():
    for c in grid():
        for b in TAGS:
            yield f'{c.key}/{b}/h1'
            if c.blend:
                yield f'{c.key}/{b}/blend'
        yield f'{c.key}/selected/h1'

def inference(values,dates,reps=5000):
    rows,paired=[],[]
    for name,(primary,terms) in contrasts().items():
        x=sum(values[key]*w for key,w in terms.items())
        paired.append(x.mean(0))
        row=dict(name=name,primary=primary,delta=x.mean(),wins=(x.mean(1)>0).sum(),
                 seed_sd=x.mean(1).std(ddof=1),terms=json.dumps(terms))
        for year in YEARS:
            row[f'y{year}']=x[:,np.char.startswith(dates,str(year))].mean()
        rows.append(row)
    df=pd.DataFrame(rows)
    matrix=np.stack(paired,1)
    for length in (10,20,60):
        ci=intervals(matrix,df.primary.to_numpy(),length,reps=reps)
        for label,v in zip(('lo','hi','family_lo','family_hi'),ci):
            df[f'{label}{length}']=v
    return df

def describe(df):
    lines=['|比较|ΔU|同时 95% 区间|正种子|','|---|---:|---|---:|']
    for r in df[df.primary].itertuples():
        lines.append(f'|{r.name}|{r.delta:+.3f}|[{r.family_lo20:+.3f}, {r.family_hi20:+.3f}]|{r.wins}/8|')
    return lines

def capacity_choices(val,g):
    # Describe validation winners only. Test outcomes are not inputs to this table.
    index=['seed','cell','budget','year']
    choices=val[index+['val_h1']].merge(g[index+['n','sampler','k','arch','params','seconds']],
                                        on=index,validate='one_to_one')
    choices=choices[choices.k.isin([1,4]) & choices.sampler.isin(['recent','spread','all'])]
    group=['seed','budget','year','n','sampler','k']
    assert (choices.groupby(group).size()==len(ARCHS)).all()
    return choices.sort_values(['val_h1','params','arch'],ascending=[False,True,True]).drop_duplicates(group)

def collect(root,reps=5000):
    dates_all=panel('dates')['dates']
    _,days=folds(dates_all)
    dates=dates_all[days]
    shape=(len(SEEDS),len(days))
    values={key:np.empty(shape) for key in keys()}
    rows,years,frames,validation=[],[],[],[]
    for i,seed in enumerate(SEEDS):
        folder=root/str(seed)
        g=pd.read_csv(folder/'geometry.csv')
        assert len(g)==len(grid())*len(TAGS)*len(YEARS) and (g.seed==seed).all()
        assert not g.duplicated(['cell','year','budget']).any()
        selections=pd.DataFrame(json.loads((folder/'selection.json').read_text()))
        assert len(selections)==len(g)
        selections['seed']=seed
        assert not selections.duplicated(['cell','year','budget']).any()
        pick=selections[selections.selected][['cell','year','budget']]
        assert len(pick)==len(grid())*len(YEARS) and not pick.duplicated(['cell','year']).any()
        selected=g.merge(pick,on=['cell','year','budget'],validate='one_to_one')
        assert len(selected)==len(pick)
        selected['budget']='selected'
        frames.extend([g,selected])
        validation.append(selections.drop(columns=['weights','val_grid'],errors='ignore'))
        with np.load(folder/'daily.npz') as data:
            np.testing.assert_array_equal(dates,data['dates'])
            assert set(data.files)==set(values)|{'dates'}
            for key in values:
                c,b,m=key.split('/')
                path=data[key]
                assert path.shape==(len(days),5) and np.isfinite(path).all()
                values[key][i]=path[:,0]
                meta=dict(cell=c,budget=b,method=m,seed=seed)
                rows.append(dict(**meta,**metrics(path)))
                for year in YEARS:
                    years.append(dict(**meta,year=year,**metrics(path[np.char.startswith(dates,str(year))])))
    g=pd.concat(frames,ignore_index=True)
    val=pd.concat(validation,ignore_index=True)
    val.to_csv(root/'validation.csv',index=False)
    winners=capacity_choices(val,g)
    winners.to_csv(root/'validation_capacity.csv',index=False)
    winners.groupby(['budget','n','sampler','k','arch']).size().rename('wins').to_csv(root/'capacity_counts.csv')
    detail=pd.DataFrame(years).merge(g,on=['seed','year','cell','budget'],validate='many_to_one')
    assert len(detail)==len(years)
    detail.to_csv(root/'yearly.csv',index=False)
    df=pd.DataFrame(rows)
    df.to_csv(root/'seeds.csv',index=False)
    group=['cell','budget']
    geom=g.drop(columns=['seed','year']).groupby(group).mean(numeric_only=True)
    avg=df.drop(columns='seed').groupby(group+['method']).mean().reset_index().join(geom,on=group)
    design=pd.DataFrame([dict(cell=c.key,arch=c.arch,sampler=c.sampler) for c in grid()])
    avg=avg.merge(design,on='cell',validate='many_to_one')
    avg.to_csv(root/'summary.csv',index=False)
    ci=inference(values,dates,reps)
    ci.to_csv(root/'contrasts.csv',index=False)
    lines=['# 数据规模、模型容量与训练预算', '',
           f'{dates[0]} 至 {dates[-1]}，{len(dates)} 个决策日。效用单位为 bp/日。详见 [方案与比较定义](source/PROTOCOL.md)。',
           '', '## 主要比较','',*describe(ci),'',
           '## 四头直接读取 H1 的联合曲线','',
           '每格为近期和均匀分块两个策略效用的算术均值。全历史只计一次。selected 使用上一年选步，每条路径跨年持仓。','',
           '|架构|日期|128|256|512|1024|2048|8 遍|等时|selected|','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for arch in ARCHS:
        for n in (*SIZES,0):
            u=[sum(values[key].mean()*w for key,w in pooled(arch,n,b).items()) for b in (*TAGS,'selected')]
            lines.append(f'|{arch}|{n or "全部"}|'+''.join(f'{v:.3f}|' for v in u))
    lines+=['','## 数据规模与历史分布','',
            '以下均为 2×128 固定 256 步。每格为日均效用，64 头融合只由过去 OOF 拟合并验证。','',
            '|日期|采样|独立 H1|四头 H1|四头融合|64 头 H1|64 头融合|','|---|---|---:|---:|---:|---:|---:|']
    for n in (*SIZES,0):
        for mode in ((*SAMPLERS,*MATCHED) if n else ('all',)):
            v=[values[arm('2x128',n,mode,k,'s256',m)].mean() for k,m in
               [(1,'h1'),(4,'h1'),(4,'blend'),(64,'h1'),(64,'blend')]]
            lines.append(f'|{n or "全部"}|{mode}|'+''.join(f'{x:.3f}|' for x in v))
    lines+=['','[全部结果](summary.csv) · [逐年](yearly.csv) · [逐种子](seeds.csv) · [配对差值](contrasts.csv) · [验证选择](validation.csv) · [按验证年选择的容量](validation_capacity.csv)',
            '','交互为正只说明相对表现发生变化，仍需检查大模型自身的绝对增益、年度稳定性和独立 H1。未经同时校正的探索性比较仅供复验。']
    (root/'REPORT.md').write_text('\n'.join(lines)+'\n')

if __name__=='__main__':
    collect(Path(sys.argv[1]))
