"""Independent annual fits. Each node owns a balanced, deterministic partition."""
import argparse
import hashlib
import json
import os
import socket
import sys
import time
from pathlib import Path
import tempfile
import shutil
import numpy as np
import torch
from topology import NODES,GPUS
from matrix import (V5,BANK,FOLDS,SEEDS,Spec,grid,choose_days,stream,manifest)
from training import fit,one,optimizer,derivatives,step

from markets import FOCUS, STUDY, TOTAL, jobs, YEARS as FOCUS_YEARS
if FOCUS:
    import pooled
    grid=jobs
    FOLDS=FOCUS_YEARS

COST={'1x64':13,'1x256':18,'2x128':33,'2x512':49,'4x512':92,'4x512r':96}

def partition(seed,year,nodes=NODES):
    rng=np.random.default_rng([seed,year,3317])
    cells=[c for c in grid() if year in c.years]
    rng.shuffle(cells)
    shards=[[] for _ in range(nodes)]
    totals=np.zeros(nodes)
    for c in sorted(cells,key=lambda x:-COST[x.arch]):
        rank=totals.argmin()
        shards[rank].append(c)
        totals[rank]+=COST[c.arch]
    for s in shards:
        rng.shuffle(s)
        if Spec() in s:
            s.remove(Spec())
            s.insert(0,Spec())
    # Rotate the slightly heavier bundles across physical cards over time.
    # Keep the historical eight-host order when selecting that topology.
    if nodes==9:
        offset=(4*(year-FOLDS[0])+SEEDS.index(seed))%nodes
        shards=shards[offset:]+shards[:offset]
    return shards

def audit_partition():
    assert len(SEEDS)==GPUS
    jobs=0
    sizes=[]
    for seed in SEEDS:
        for year in FOLDS:
            split=partition(seed,year)
            combined=[c for shard in split for c in shard]
            assert len(split)==NODES and all(split)
            assert len(set(combined))==len(combined)
            assert set(combined)=={c for c in grid() if year in c.years}
            jobs+=len(combined)
            sizes.append([sum(COST[c.arch] for c in shard) for shard in split])
    assert jobs==TOTAL
    loads=np.asarray(sizes).reshape(GPUS,len(FOLDS),NODES).sum(axis=1)
    print('unique annual fits',jobs,'estimated load by node',loads.sum(0).tolist(),
          'per GPU min/max',int(loads.min()),int(loads.max()))

def atomic(path,record):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(f'.{path.name}.{os.getpid()}.{socket.gethostname()}')
    tmp.write_text(json.dumps(record,allow_nan=False))
    os.replace(tmp,path)

def calibrate(p,year,seed):
    # Match the main trajectory's first 256 updates on this physical card.
    c=Spec()
    days=choose_days(p.dates,p.state,year,c,seed)
    idx=torch.as_tensor(stream(days,seed)[:256],device=p.x.device)
    torch.manual_seed(seed)
    net=fit.Net(p.x.shape[-1],c.net).to(p.x.device)
    opt=optimizer(net)
    derivatives(p,net,idx[0])
    net.zero_grad(set_to_none=True)
    times=[step(p,net,opt,j)[0] for j in idx]
    assert len(times)==256 and min(times)>0.
    return sum(times)

def train(root,rank,slot):
    assert 0<=rank<NODES and 0<=slot<GPUS
    seed=SEEDS[slot]
    assert torch.cuda.device_count()==1 and 'H20' in torch.cuda.get_device_name(0)
    torch.use_deterministic_algorithms(True)
    p=pooled.Panels(V5) if FOCUS else fit.Inputs(V5/BANK)
    for year in FOLDS:
        shard=partition(seed,year)[rank]
        ref=root/'timing'/str(rank)/str(seed)/f'{year}.json'
        cap=None
        if ref.exists():
            cap=json.loads(ref.read_text())['cap']
        elif Spec() not in shard:
            cap=(pooled.calibrate if FOCUS else calibrate)(p,year,seed)
            atomic(ref,dict(cap=cap,seed=seed,year=year,shard=rank,source='calibration'))
        for spec in shard:
            folder=root/str(seed)/spec.key/str(year)
            if folder.exists():
                rec=json.loads((folder/'record.json').read_text())
                assert (rec['cell'],rec['seed'],rec['year'],rec['shard'])==(spec.key,seed,year,rank)
                if FOCUS:
                    assert all((folder/(tag+'_'+name+'.npy')).is_file() for tag in rec['points'] for name in pooled.books(spec))
                    assert (folder/'audit.npz').is_file()
                else:
                    assert all((folder/(v['file']+'.npy')).is_file() for v in rec['points'].values())
            else:
                folder.parent.mkdir(parents=True,exist_ok=True)
                tmp=Path(tempfile.mkdtemp(prefix='.partial-',dir=folder.parent))
                rec=(pooled.run(p,spec,seed,year,cap,tmp) if FOCUS else
                     one(p,tmp,spec,seed,year,None if spec==Spec() else cap))
                rec['shard']=rank
                atomic(tmp/'record.json',rec)
                os.rename(tmp,folder)
            if spec==Spec() and cap is None:
                cap=rec['cap']
                atomic(ref,dict(cap=cap,seed=seed,year=year,shard=rank,source='s256'))
            assert cap==rec['cap']
            print(year,seed,spec.key,rec['points']['s2048']['seconds'],rec['points']['clock']['steps'],flush=True)

def check_run(root,rank):
    audit_partition()
    if not 0<=rank<NODES:
        raise ValueError('Invalid node rank')
    if torch.cuda.device_count()!=GPUS:
        raise RuntimeError('Need exactly 8 GPUs visible to each node process')
    devices=[torch.cuda.get_device_name(i) for i in range(GPUS)]
    assert all('H20' in d for d in devices)
    source=Path(__file__).resolve().parent
    # Never snapshot local controller settings, hostnames or unrelated files.
    files=sorted(source/name for name in (source/'CODE_FILES').read_text().splitlines())
    digest=hashlib.sha256()
    for f in files:
        digest.update(f.relative_to(source).as_posix().encode()+b'\0'+f.read_bytes())
    if (V5/'INPUTS.sha256').is_file():
        digest.update((V5/'INPUTS.sha256').read_bytes())
    info=dict(study=STUDY,nodes=NODES,sha256=digest.hexdigest(),torch=torch.__version__,numpy=np.__version__,devices=devices,
              cuda=torch.version.cuda,local_slots=os.environ.get('CUDA_VISIBLE_DEVICES','all'))
    shared={k:v for k,v in info.items() if k!='local_slots'}
    # Launch shell holds an exclusive metadata lock during this function.
    infofile=root/'experiment.json'
    if infofile.exists():
        assert json.loads(infofile.read_text())==shared,'changed code, GPU type or environment'
    else:
        atomic(root/'design.json',[dict(**vars(c),key=c.key) for c in jobs()] if FOCUS else manifest())
        dest=root/'source'
        dest.mkdir(exist_ok=True)
        (dest/'shared').mkdir(exist_ok=True)
        for f in files:
            shutil.copyfile(f,dest/f.relative_to(source))
        atomic(infofile,shared)
    atomic(root/'nodes'/f'{rank}.json',dict(info,host=socket.gethostname(),time=time.time()))

if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='audit':
        audit_partition()
    elif mode=='init':
        check_run(Path(sys.argv[2]),int(sys.argv[3]))
    elif mode=='train':
        train(Path(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]))
    else:
        raise ValueError(mode)
