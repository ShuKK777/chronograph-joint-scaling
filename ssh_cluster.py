"""SSH orchestration with shared and per-node storage. No remote credential copying."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from markets import STUDY,FOCUS,TOTAL
from topology import NODES,GPUS,WORLD
import json,os,shlex,subprocess,sys,re,uuid,shutil,fcntl

HERE=Path(__file__).resolve().parent
OUT=Path(os.environ.get('OUT',HERE.parent/'h20-run')).resolve()
DATA=Path(os.environ.get('JOINT_V5',HERE.parent/'inputs')).resolve()
REMOTE=os.environ.get('REMOTE_BASE','joint-scaling-h20')
ENV=os.environ.get('REMOTE_ENV','')
SSH=['ssh','-T','-o','BatchMode=yes','-o','ConnectTimeout=20','-o','ServerAliveInterval=30',
     '-o','ServerAliveCountMax=12']
quote=shlex.quote

def hosts(file):
    items=[x.split('#',1)[0].strip() for x in Path(file).read_text().splitlines()]
    items=list(filter(bool,items))
    if len(set(items))!=NODES or len(items)!=NODES or not all(re.fullmatch(r'[a-zA-Z0-9_][a-zA-Z0-9_.@-]*',h) for h in items):
        raise ValueError(f'Expected {NODES} different SSH aliases, one per line. Use ~/.ssh/config for ports and keys.')
    return items

def remote(h,cmd,capture=False):
    prefix='set -eo pipefail; umask 077; '
    if ENV:
        prefix+='source '+quote(ENV)+'; '
    return subprocess.run([*SSH,h,'bash -c '+quote(prefix+cmd)],check=True,text=True,
                          stdout=subprocess.PIPE if capture else None).stdout

def sync(src,dest,filters=()):
    subprocess.run(['rsync','-a','--partial-dir=.rsync-tmp','--no-owner','--no-group',
                    '-e',shlex.join(SSH),*filters,src,dest],check=True)

def pool(fn,items,n=NODES):
    with ThreadPoolExecutor(max_workers=n) as workers:
        return list(workers.map(fn,items))

def gpu_check(rows):
    if len(rows)!=NODES or any(len(row['devices'])!=GPUS for row in rows):
        raise ValueError(f'Expected {GPUS} GPU UUIDs on each of {NODES} nodes')
    ids=[gpu for row in rows for gpu in row['devices']]
    if len(ids)!=WORLD or len(set(ids))!=WORLD:
        raise ValueError(f'Expected {WORLD} unique H20 UUIDs across {NODES} servers')
    if len(set(tuple(row['versions']) for row in rows))!=1:
        raise ValueError('Match Python, PyTorch, CUDA, NumPy, pandas and Numba on all nodes')

def status():
    cfg=OUT/'ssh-config.json'
    if (OUT/'DONE').exists() or not cfg.exists() or json.loads(cfg.read_text())['mode']=='shared':
        subprocess.run([sys.executable,'-B','status.py',str(OUT)],check=True)
        return
    config=json.loads(cfg.read_text())
    def inspect(pair):
        i,host=pair
        path=config['base']+'/node-'+str(i)+'/out'
        cmd=f'cd {quote(path)} && find . -mindepth 4 -maxdepth 4 -type f -name record.json ! -path "*/.partial-*/*" | wc -l'
        try:
            count=int(remote(host,cmd,True).splitlines()[-1])
        except (subprocess.CalledProcessError,ValueError,IndexError):
            count=None
        return i,count
    counts=pool(inspect,enumerate(config['hosts']))
    print('Per node:',counts)
    print('Confirmed completed fits:',sum(n for _,n in counts if n is not None),'/',TOTAL)
    print('Final report ready:',(OUT/'DONE').is_file())

def main(action,file):
    if not re.fullmatch(r'/?[a-zA-Z0-9_][a-zA-Z0-9_./-]*',REMOTE) or '..' in REMOTE.split('/'):
        raise ValueError('REMOTE_BASE must be a simple absolute or home-relative path')
    nodes=hosts(file)
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/'.coordinator').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        coordinate(action,nodes)

def coordinate(action,nodes):
    if (OUT/'DONE').exists():
        print('Already complete',OUT);return
    token=uuid.uuid4().hex
    probe=OUT/('.probe-'+token)
    probe.write_text(token)
    def inspect(h):
        body=f"""import os,sys,torch,numpy,pandas,numba,json,subprocess,shutil
from pathlib import Path
p=Path({str(probe)!r})
shared=p.is_file() and p.read_text()=={token!r} and Path({str(HERE/'cluster.py')!r}).is_file() and Path({str(DATA/'cn/X.npy')!r}).is_file()
assert torch.cuda.device_count()==8 and all('H20' in torch.cuda.get_device_name(i) for i in range(8))
ids=subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],text=True).splitlines()
assert shutil.which('flock')
if sys.flags.optimize: raise RuntimeError('Disable PYTHONOPTIMIZE for this workflow')

print(json.dumps(dict(shared=shared,devices=ids,rsync=bool(shutil.which('rsync')),versions=[sys.version.split()[0],str(torch.__version__),torch.version.cuda,numpy.__version__,pandas.__version__,numba.__version__])))"""
        return json.loads(remote(h,'PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python python -B -c '+quote(body),True).splitlines()[-1])
    try:
        rows=pool(inspect,nodes)
    finally:
        probe.unlink(missing_ok=True)
    gpu_check(rows)
    shared=all(row['shared'] for row in rows)
    if os.environ.get('FORCE_RSYNC')=='1':
        shared=False
    if not shared and (not shutil.which('rsync') or not all(row['rsync'] for row in rows)):
        raise RuntimeError('Install rsync on coordinator and nodes for non-shared mode')
    mode='shared' if shared else 'rsync'
    print(f'Verified {WORLD} H20s. Mode:',mode,'versions:',rows[0]['versions'],flush=True)
    if action=='ssh-check':
        return
    config=dict(study=STUDY,mode=mode,hosts=nodes,versions=rows[0]['versions'],base=REMOTE)
    dest=OUT/'ssh-config.json'
    if dest.exists():
        assert json.loads(dest.read_text())==config,'Keep the same hosts and storage when resuming'
    else:
        dest.write_text(json.dumps(config))
    from fetch import entries,MANIFEST
    transfer=OUT/'private-input-files'
    transfer.write_text(''.join(n+'\n' for n in [MANIFEST,*entries(DATA)]))
    jobs=list(enumerate(nodes))
    def stage(job):
        rank,h=job
        base=f'{REMOTE}/node-{rank}'
        remote(h,f'mkdir -p {base}/code {base}/inputs {base}/out')
        sync(str(HERE)+'/',f'{h}:{base}/code/',['--files-from='+str(HERE/'CODE_FILES')])
        sync(str(DATA)+'/',f'{h}:{base}/inputs/',['--copy-links','--files-from='+str(transfer)])
        remote(h,f'cd {base}/code && export DATA_DIR="$PWD/../inputs" && source env.sh && python -B fetch.py')
    if not shared:
        # Output aggregation requires substantial local space on first launch.
        for name in transfer.read_text().splitlines():
            if not (DATA/name).is_file():
                raise ValueError('Missing verified input '+name)
        pool(stage,jobs,3)
    def launch(job):
        rank,h=job
        if shared:
            cmd=f'cd {quote(str(HERE))} && export DATA_DIR={quote(str(DATA))} OUTPUT_DIR={quote(str(OUT))} TRAIN_ONLY=0'
        else:
            cmd=f'cd {REMOTE}/node-{rank}/code && export DATA_DIR="$PWD/../inputs" OUTPUT_DIR="$PWD/../out" TRAIN_ONLY=1'
        remote(h,cmd+f' && export JOINT_NODES={NODES} JSTUDY={STUDY} && bash node.sh {rank}')
    pool(launch,jobs)
    if shared:
        assert (OUT/'DONE').is_file()
        return
    # The controller collects complete annual records only; files are disjoint across nodes.
    def gather(job):
        rank,h=job
        src=f'{h}:{REMOTE}/node-{rank}/out/'
        sync(src,str(OUT)+'/', ['--exclude=.*','--exclude=source/','--exclude=experiment.json','--exclude=logs/'])
        sync(src+'experiment.json',str(OUT/f'environment-{rank}.json'))
    pool(gather,jobs,3)
    checks=[json.loads((OUT/f'environment-{r}.json').read_text()) for r in range(NODES)]
    assert all(c==checks[0] and c['nodes']==NODES for c in checks)
    assert all((OUT/f'nodes/{r}.trained').exists() for r in range(NODES))
    assert len(list(OUT.glob('[0-9]*/*/*/record.json')))==TOTAL
    frozen=OUT/'source'
    frozen.mkdir(exist_ok=True)
    for name in (HERE/'CODE_FILES').read_text().splitlines():
        (frozen/name).parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(HERE/name,frozen/name)
    def cpu(script,*args):
        subprocess.run([sys.executable,'-Bu',script,str(OUT),*args],check=True,cwd=frozen,
                       env=dict(os.environ,CUDA_VISIBLE_DEVICES=''))
    script='market_report.py' if FOCUS else 'score.py'
    pool(lambda i:cpu(script,str(i)),range(GPUS),int(os.environ.get('CPU_JOBS',4)))
    cpu('market_report.py' if FOCUS else 'analysis.py')
    if not FOCUS:
        cpu('extrapolate.py',str(OUT))
    (OUT/'DONE').touch()
    print('Finished',OUT/'REPORT.md')

if __name__=='__main__':
    if sys.argv[1]=='ssh-status':
        status()
    else:
        main(*sys.argv[1:])
