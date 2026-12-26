"""Predefined data, architecture, and training-budget axes."""
import os
import sys
from pathlib import Path
from dataclasses import dataclass
import numpy as np
from snapshot import BANK,CN

V5=Path(os.environ.get('JOINT_V5',Path(__file__).resolve().parents[1]))
os.environ['DIVERSITY_V5']=str(V5)
sys.path.insert(0,str(Path(__file__).resolve().parent/'shared'))
import design
import plan
from design import BATCH, FOLDS, YEARS, SEEDS, WINDOW, cut, train_days, split
from plan import blocks, annual, SCALE, COST, panel

SIZES=(700,1000,1400,2000)
SAMPLERS=('recent','spread','random','regime','cover')
MATCHED=('compact','spaced')
ARCHS=('1x64','1x256','2x128','2x512','4x512','4x512r')
STEPS=(128,256,512,1024,2048)
EPOCHS=8
TAGS=tuple('s'+str(i) for i in STEPS)+('pass8','clock')
MICRO=32

@dataclass(frozen=True)
class Spec:
    arch:str='2x128'
    n:int=0
    sampler:str='all'
    k:int=4

    def __post_init__(self):
        if (self.arch not in ARCHS or self.k not in (1,4,64)
            or not ((self.n==0 and self.sampler=='all') or
                    (self.n in SIZES and self.sampler in SAMPLERS+MATCHED))):
            raise ValueError(self)
    @property
    def key(self):
        return f'{self.arch}_k{self.k}_{self.sampler}_{self.n or "full"}'
    @property
    def net(self):
        d,w=self.arch.rstrip('r').split('x')
        return plan.Cell(int(d),int(w),self.k,residual=self.arch.endswith('r'))
    @property
    def blend(self):
        return self.arch=='2x128' and self.k!=1
    @property
    def years(self):
        # For H1 only, 2022 supplies a strictly past validation path for 2023.
        return FOLDS if self.blend else (YEARS[0]-1,*YEARS)

def grid():
    cells=[Spec()]
    for k in (1,4,64):
        cells.append(Spec(k=k))
        cells.extend(Spec('2x128',n,s,k) for s in SAMPLERS+MATCHED for n in SIZES)
    for arch in ARCHS:
        for k in (1,4):
            cells.append(Spec(arch,k=k))
            cells.extend(Spec(arch,n,s,k) for s in ('recent','spread') for n in SIZES)
    return list(dict.fromkeys(cells))

def choose_days(dates,state,year,spec,seed):
    available=train_days(dates,year,'all')
    n,mode=spec.n,spec.sampler
    if not n:
        return available
    if len(available)<n:
        raise ValueError(f'{year} has fewer than {n} eligible dates')
    if mode in MATCHED:
        # Exactly five runs, both ending at the same last eligible date.
        # 20 unselected dates between adjacent runs ensure disjoint 20-day windows.
        size=n//5
        spacing=size+20
        width=len(available)-size
        if width<4*spacing:
            raise ValueError('insufficient history for matched inputs')
        starts=(width-spacing*np.arange(4,-1,-1) if mode=='compact'
                else np.linspace(0,width,5,dtype=int))
        days=available[(starts[:,None]+np.arange(size)).ravel()]
        assert input_count(days)==n+5*(WINDOW-1)
    else:
        idx,x,bins=blocks(available,state)
        number=n//20
        rng=np.random.default_rng([seed,year])
        if mode=='recent':
            ix=np.arange(len(idx)-number,len(idx))
        elif mode=='spread':
            ix=[rng.choice(g) for g in np.array_split(np.arange(len(idx)),number)]
        elif mode=='random':
            ix=rng.choice(len(idx),number,replace=False)
        elif mode=='regime':
            groups=[list(rng.permutation(np.flatnonzero(bins==b))) for b in rng.permutation(np.unique(bins))]
            ix=[]
            while len(ix)<number:
                for g in groups:
                    if g and len(ix)<number:
                        ix.append(g.pop())
        elif mode=='cover':
            ix=[rng.integers(len(idx))]
            dist=np.full(len(idx),np.inf)
            while len(ix)<number:
                dist=np.minimum(dist,((x-x[ix[-1]])**2).sum(1))
                dist[ix]=-1
                ix.append(dist.argmax())
        else:
            raise ValueError(mode)
        days=np.sort(idx[ix].ravel())
    assert len(days)==n and (np.diff(days)>0).all()
    assert days.min()>=WINDOW-1 and days.max()+21<cut(dates,year)
    return days

def input_count(days):
    # Size of the union of calendar-date windows. Securities can differ.
    return int(WINDOW+np.minimum(WINDOW,np.diff(np.unique(days))).sum())

def stream(days,seed):
    rng=np.random.default_rng(seed)
    total=STEPS[-1]*BATCH
    return np.concatenate([rng.permutation(days) for _ in range(1+total//len(days))])[:total].reshape(-1,BATCH)

def manifest():
    return [dict(**vars(c),key=c.key,years=c.years,blend=c.blend) for c in grid()]

if __name__=='__main__':
    import json
    print(json.dumps(manifest(),indent=2))
