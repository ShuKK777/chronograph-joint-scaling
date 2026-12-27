from pathlib import Path
from collections import defaultdict
from statistics import median
from datetime import datetime
import sys,json
from topology import NODES
from cluster import SEEDS,FOLDS,partition,COST,TOTAL
root=Path(sys.argv[1])
jobs=defaultdict(list)
counts=defaultdict(int)
pending=defaultdict(list)
for seed in SEEDS:
    for year in FOLDS:
        for rank,shard in enumerate(partition(seed,year)):
            for c in shard:
                path=root/str(seed)/c.key/str(year)/'record.json'
                if path.is_file():
                    record=json.loads(path.read_text())
                    counts[rank,seed]+=1
                    jobs[c.arch].append(record['points']['s2048']['seconds'])
                else:
                    pending[rank,seed].append(c.arch)
print('Completed fits:',sum(counts.values()),'/',TOTAL)
print('Per node:',[sum(counts[r,s] for s in SEEDS) for r in range(NODES)])
print('Median seconds per 2048 updates:',{k:round(median(v),2) for k,v in jobs.items()})
print('Failure markers:',[p.name for p in (root/'nodes').glob('*.failed')])
print('Final report ready:',(root/'DONE').is_file())

if jobs and pending:
    correction=median([median(v)/COST[k] for k,v in jobs.items()])
    seconds={k:(median(jobs[k]) if k in jobs else correction*w) for k,w in COST.items()}
    print('Estimated hours of remaining updates on the busiest slot (excludes scoring, I/O and calibration):',
          round(max(sum(seconds[a] for a in queue) for queue in pending.values())/3600,2))
    print('Architectures still estimated from relative weights:',sorted(set(COST)-set(jobs)))
