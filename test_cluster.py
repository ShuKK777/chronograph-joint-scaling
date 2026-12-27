import unittest
from topology import NODES,GPUS
from cluster import partition,SEEDS,FOLDS,Spec,grid,COST
class ClusterTest(unittest.TestCase):
    def test_partition(self):
        count=0
        for seed in SEEDS:
            for year in FOLDS:
                shards=partition(seed,year)
                self.assertEqual(shards,partition(seed,year))
                expected=[c for c in grid() if year in c.years]
                self.assertCountEqual(sum(shards,[]),expected)
                self.assertEqual(len(shards),NODES)
                self.assertTrue(all(shards))
                self.assertTrue(all(Spec() not in s or s[0]==Spec() for s in shards))
                loads=[sum(COST[c.arch] for c in s) for s in shards]
                self.assertLessEqual(max(loads)-min(loads),max(COST.values()))
                count+=len(expected)
        self.assertEqual(count,8472)

    def test_scaling_heldout(self):
        import numpy as np
        import pandas as pd
        from extrapolate import estimate
        x=np.array([700,1000,1400,2000])
        y=3.-4.*(x/x.min())**(-.5)
        df=pd.DataFrame([y,y+2.,y-1.,y-3.],columns=x,index=pd.Index(range(2023,2027),name='year'))
        fit=estimate(df)
        self.assertTrue((fit.p==.5).all())
        np.testing.assert_allclose(fit.power,fit.actual,atol=1.e-8)
        df[2000]+=10.
        np.testing.assert_allclose(fit.power,estimate(df).power)

    def test_ssh_checks(self):
        import ssh_cluster as ssh
        from pathlib import Path
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as tmp:
            p=Path(tmp)/'hosts'
            p.write_text(''.join('h20-'+str(i)+' # node\n' for i in range(NODES)))
            self.assertEqual(len(ssh.hosts(p)),NODES)
            p.write_text('h20-same\n'*NODES)
            with self.assertRaises(ValueError):
                ssh.hosts(p)
        rows=[dict(devices=list(range(i*8,i*8+8)),versions=['x']) for i in range(NODES)]
        ssh.gpu_check(rows)
        with self.assertRaises(ValueError):
            ssh.gpu_check(rows[:-1])
        rows[1]=rows[0]
        with self.assertRaises(ValueError):
            ssh.gpu_check(rows)

    def test_snapshot_only_includes_distribution_files(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        import cluster
        expected=set(Path('CODE_FILES').read_text().splitlines())
        self.assertTrue({'local.sh','hosts.txt'}.isdisjoint(expected))
        with TemporaryDirectory() as tmp, patch.object(cluster.torch.cuda,'device_count',return_value=8), \
                patch.object(cluster.torch.cuda,'get_device_name',return_value='H20'):
            root=Path(tmp)
            cluster.check_run(root,0)
            source=root/'source'
            self.assertEqual(expected,{p.relative_to(source).as_posix() for p in source.rglob('*') if p.is_file()})

    def test_both_topologies_cover_same_tasks(self):
        for year in FOLDS:
            eight,nine=[partition(SEEDS[0],year,n) for n in (8,9)]
            self.assertEqual((len(eight),len(nine)),(8,9))
            self.assertTrue(all(nine))
            self.assertCountEqual(sum(eight,[]),sum(nine,[]))
        self.assertEqual(GPUS,len(SEEDS))

    def test_shared_launch_concurrent(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from threading import Barrier
        from unittest.mock import patch
        import ssh_cluster as ssh
        import json
        hosts=['host'+str(i) for i in range(NODES)]
        ready=Barrier(NODES,timeout=10)
        with TemporaryDirectory() as tmp, patch.object(ssh,'OUT',Path(tmp)):
            def remote(host,cmd,capture=False):
                r=hosts.index(host)
                if capture:
                    return json.dumps(dict(shared=True,devices=list(range(r*8,r*8+8)),versions=['x']))
                self.assertIn(f'JOINT_NODES={NODES} ',cmd)
                self.assertTrue(cmd.endswith(f'bash node.sh {r}'))
                ready.wait()
                if not r:
                    (ssh.OUT/'DONE').touch()
            with patch.object(ssh,'hosts',return_value=hosts),patch.object(ssh,'remote',remote), \
                 patch('fetch.entries',return_value={}):
                ssh.main('ssh','unused')

    def test_node_script_barriers_and_scoring(self):
        # Mock only Python workers. Real Bash and flock exercise rank bounds,
        # resume markers and both shared-storage barriers without GPU access.
        from tempfile import TemporaryDirectory
        from pathlib import Path
        import os,shutil,subprocess
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            for name in ('node.sh','env.sh'):
                shutil.copyfile(name,root/name)
            shim=root/'python'
            shim.write_text('#!/bin/bash\necho "$*" >> "$OUT/calls"\n')
            shim.chmod(0o700)
            for n in (8,9):
                out=root/str(n)
                nodes=out/'nodes'
                nodes.mkdir(parents=True)
                (out/'source').mkdir()
                env=dict(os.environ,OUTPUT_DIR=str(out),JOINT_NODES=str(n),
                         PATH=str(root)+':'+os.environ['PATH'],TRAIN_ONLY='0',
                         JSTUDY='indices',CUDA_VISIBLE_DEVICES='0,1,2,3,4,5,6,7')
                def run(rank,ok=True):
                    rc=subprocess.run(['bash',str(root/'node.sh'),str(rank)],env=env,
                                      capture_output=True,text=True,timeout=10)
                    self.assertEqual(rc.returncode,0 if ok else 2,rc.stderr)
                run(n,False)
                for i in range(n-1):
                    (nodes/f'{i}.trained').touch()
                run(n-1)
                for i in reversed(range(n-1)):
                    run(i)
                run(n-1)
                calls=(out/'calls').read_text().splitlines()
                self.assertEqual(sum('cluster.py train' in c for c in calls),8)
                scores=[c.split()[-1] for c in calls if 'market_report.py' in c and c.split()[-1].isdigit()]
                self.assertCountEqual(scores,[str(i) for i in range(8)])
                self.assertEqual(len(list(nodes.glob('*.scored'))),n)
                self.assertTrue((out/'DONE').exists())

    def test_rsync_gathers_every_host_scores_only_seeds(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        import ssh_cluster as ssh
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            hosts=['host'+str(i) for i in range(NODES)]
            (root/'INPUTS.sha256').touch()
            calls=[]
            def remote(h,cmd,capture=False):
                r=hosts.index(h)
                if capture:
                    return json.dumps(dict(shared=False,rsync=True,devices=list(range(8*r,8*r+8)),versions=['x']))
                if 'bash node.sh' in cmd:
                    self.assertIn('TRAIN_ONLY=1',cmd)
                    self.assertTrue(cmd.endswith(f'bash node.sh {r}'))
            def sync(src,dest,filters=()):
                if ':' not in src:
                    return
                r=hosts.index(src.split(':')[0])
                if src.endswith('experiment.json'):
                    Path(dest).write_text(json.dumps(dict(nodes=NODES)))
                else:
                    (root/'nodes').mkdir(exist_ok=True)
                    (root/'nodes'/f'{r}.trained').touch()
                    folder=root/str(r)/'mock'/'2022'
                    folder.mkdir(parents=True)
                    (folder/'record.json').touch()
            def cpu(argv,**kwargs):
                calls.append(argv[2:])
            with patch.multiple(ssh,OUT=root,DATA=root,TOTAL=NODES,FOCUS=True,remote=remote,sync=sync), \
                 patch.object(ssh,'hosts',return_value=hosts),patch('fetch.entries',return_value={}), \
                 patch.object(ssh.shutil,'which',return_value='rsync'),patch.object(ssh.subprocess,'run',cpu):
                ssh.main('ssh','unused')
            self.assertEqual(len(calls),len(SEEDS)+1)
            self.assertCountEqual([int(args[-1]) for args in calls[:-1]],range(len(SEEDS)))
            self.assertEqual(calls[-1],['market_report.py',str(root)])
            self.assertEqual(len(list(root.glob('environment-*.json'))),NODES)
            self.assertTrue((root/'DONE').exists())
