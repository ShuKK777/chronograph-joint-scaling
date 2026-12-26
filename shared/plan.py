"""Frozen market inputs and preregistered cells. Import has no run side effects."""
import hashlib
import os
import sys
from dataclasses import dataclass
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
V5 = Path(os.environ.get('DIVERSITY_V5', HERE.parent))
BASE = V5
from markets import TARGET
INDEX = 'ece1d673d6b8a59a5d94da01e88badfeffcbd631f7b8266481950f07e9f87a92'
from design import (SEEDS, YEARS, FOLDS, WINDOW, BATCH, UPDATES, SCALE, FIRST,
                    draws, train_days, cut, split)

SAMPLERS = ('recent', 'spread', 'regime', 'cover', 'random')
WIDTHS = (128, 256, 512)
DEPTHS = (1, 2, 4)
MICRO = 4
COST = 15

@dataclass(frozen=True)
class Cell:
    d: int = 2
    w: int = 128
    k: int = 4
    sampler: str = 'all'
    residual: bool = False
    decor: bool = False
    repeat: bool = False

    @property
    def key(self):
        variant = ('_skip' if self.residual else '') + ('_decor' if self.decor else '')
        return f'd{self.d}w{self.w}k{self.k}_{self.sampler}' + variant + ('_repeat' if self.repeat else '')

def cells():
    # First fit defines the clock allowance, separately for each seed and fold.
    out = [Cell()]
    out += [Cell(d,w) for w in WIDTHS for d in DEPTHS]
    out += [Cell(d,w,1) for d,w in ((1,64),(2,128),(4,128),(2,512),(4,512))]
    out += [Cell(1,64)] + [Cell(k=k) for k in (16,32,64)] + [Cell(k=64,repeat=True)]
    out += [Cell(4,128,k,residual=r,decor=c) for k in (4,16)
            for r in (False,True) for c in (False,True)]
    out += [Cell(4,w,residual=True) for w in (256,512)]
    out += [Cell(k=k,sampler=s) for k in (4,64) for s in SAMPLERS]
    result = list(dict.fromkeys(out))
    assert len({c.key for c in result}) == len(result)
    return result

def digest(path):
    with open(path, 'rb') as fh:
        h = hashlib.sha256()
        for chunk in iter(lambda: fh.read(4 << 20), b''):
            h.update(chunk)
        return h.hexdigest()

def panel(keys):
    return {k: np.load(BASE/TARGET/f'{k}.npy', mmap_mode='r') for k in keys.split()}

def annual(dates, year):
    return np.arange(cut(dates,year), min(len(dates)-2,cut(dates,year+1)))

def blocks(days, state):
    # Fixed non-overlapping 20-day blocks ending at the last eligible date.
    idx = days[-(len(days)//20)*20:].reshape(-1,20)
    x = state[idx].astype(float)
    features = np.column_stack([x.mean(1),x.std(1)])
    f = (features-features.mean(0))/features.std(0).clip(min=1e-6)
    # Median volatility x trend sign x dispersion (8 possible strata).
    bins = (features[:,[0,2,3]] > np.median(features[:,[0,2,3]],0)) @ [1,2,4]
    return idx,f,bins

def select(dates,state,year,mode,seed):
    all_days = train_days(dates,year,'all')
    idx,x,bins = blocks(all_days,state)
    # Use a multiple of 20 so there are no partial blocks in any arm.
    n = len(train_days(dates,year,'3'))//20
    rng = np.random.default_rng([seed,year])
    if mode=='all':
        return all_days
    if mode=='recent':
        choice = np.arange(len(idx)-n,len(idx))
    elif mode=='spread':
        choice = [rng.choice(a) for a in np.array_split(np.arange(len(idx)),n)]
    elif mode=='random':
        choice = rng.choice(len(idx),n,replace=False)
    elif mode=='regime':
        groups = [list(rng.permutation(np.flatnonzero(bins==b))) for b in rng.permutation(np.unique(bins))]
        choice = []
        while len(choice)<n:
            for group in groups:
                if group and len(choice)<n:
                    choice.append(group.pop())
    elif mode=='cover':
        # Randomized start, then farthest-first in the eligible block space.
        choice = [rng.integers(len(idx))]
        dist = np.full(len(idx),np.inf)
        while len(choice)<n:
            dist = np.minimum(dist,((x-x[choice[-1]])**2).sum(1))
            dist[choice] = -1
            choice.append(dist.argmax())
    else:
        raise ValueError(mode)
    days = np.sort(idx[choice].ravel())
    assert len(np.unique(days))==20*n and days[-1]+21<cut(dates,year)
    return days

def diversity(dates,state,year,days):
    idx,x,bins = blocks(train_days(dates,year,'all'),state)
    used = np.isin(idx,days).any(1)
    dist = np.sqrt(((x[:,None]-x[used])**2).sum(2))
    p = np.bincount(bins[used])/used.sum()
    p = p[p>0]
    return dict(regimes=float(np.exp(-p@np.log(p))), nearest=float(dist.min(1).mean()),
                spread=float(dist[used].mean()), span=int(np.ptp(days))+1,
                age=float(cut(dates,year)-days.mean()), unique=int(len(days)))
