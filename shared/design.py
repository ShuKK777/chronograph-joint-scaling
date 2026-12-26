"""Pre-specified cells. Importing this module never starts an experiment."""
from pathlib import Path
from typing import NamedTuple
import numpy as np

ROOT = Path(__file__).resolve().parent
SOURCES = ROOT.parent/'data_ext'
POOLS = dict(cn=800, us_etf=80, us_equities=500)
SEEDS = (42,101,202,303,404,505,606,707)
HEADS = (1,5,10,20)
YEARS = (2023,2024,2025,2026)
FOLDS = tuple(range(YEARS[0]-4,YEARS[-1]+1))
HISTORY = ('3','5','8','12','all','spread3')
SIZES = ((1,32),(2,32),(1,64),(2,64),(2,128),(4,128))
BATCH, UPDATES, EPOCHS = 32,256,4
WINDOW, FIRST = 20,80
SCALE, COSTS = .0015,(5,15,30)
STEPS = 12
class Cell(NamedTuple):
    market: str
    history: str
    depth: int
    width: int
    budget: str

    @property
    def key(self):
        return '_'.join(map(str,self))

    @property
    def anchor(self):
        return (self.market=='cn' and self.history=='all' and self.budget in ('updates','clock')
                and (self.depth,self.width) in ((1,32),(2,64),(4,128)))

    @property
    def costs(self):
        return COSTS if self.anchor and self.budget=='updates' and self.depth<4 else (15,)

def cells(market):
    if market!='cn':
        return [Cell(market,h,d,w,'updates') for h,d,w in [('3',1,32),('all',1,32),('all',2,64)]]
    x = [Cell('cn',h,1,32,b) for b in ('updates','epochs') for h in HISTORY]
    x += [Cell('cn','all',d,w,b) for b in ('updates','clock') for d,w in SIZES]
    x += [Cell('cn','all',0,0,'updates'),Cell('cn','3',2,64,'updates')]
    return list(dict.fromkeys(x))

def cut(dates,year):
    return int(np.searchsorted(dates,str(year)))

def train_days(dates,year,history):
    # exit open t+1+h must strictly precede the first prediction day.
    start = cut(dates,year)
    stop = start-max(HEADS)-1
    def tail(n):
        return np.arange(max(FIRST,cut(dates,year-n)),stop)
    if history=='spread3':
        # Uniformly spaced groups of 20 sessions with exactly the 3-year count.
        count = len(tail(3))
        parts = np.array_split(np.arange(FIRST,stop), (count+19)//20)
        need = np.array_split(np.arange(count),len(parts))
        a = np.concatenate([p[:len(n)] for p,n in zip(parts,need)])
        assert len(a)==count
    else:
        a = np.arange(FIRST,stop) if history=='all' else tail(int(history))
    assert len(a)>=128 and a[-1]+21<start and (np.diff(a)>0).all()
    return a

def split(dates,year):
    a,b,c,d = (cut(dates,y) for y in (year-4,year-1,year,year+1))
    train,val,test = np.arange(a,b-2),np.arange(b,c-2),np.arange(c,min(d,len(dates)-2))
    assert train[-1]+2<b and val[-1]+2<c and test[-1]+2<len(dates)
    return train,val,test

def schedule(days,rng,limit):
    # Exact passes, including the last short minibatch.
    i = 0
    while i<limit:
        perm = rng.permutation(days)
        for j in range(0,len(days),BATCH):
            if i==limit:
                return
            i+=1
            yield perm[j:j+BATCH]

def draws(days,seed):
    # Exact BATCH dates per step across different history lengths.
    rng = np.random.default_rng(seed)
    seq = np.concatenate([rng.permutation(days) for _ in range(1+UPDATES*BATCH//len(days))])
    return seq[:UPDATES*BATCH].reshape(UPDATES,BATCH)
