import unittest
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
                self.assertEqual(len(shards),8)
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
            p.write_text(''.join('h20-'+str(i)+' # node\n' for i in range(8)))
            self.assertEqual(len(ssh.hosts(p)),8)
            p.write_text('h20-same\n'*8)
            with self.assertRaises(ValueError):
                ssh.hosts(p)
        rows=[dict(devices=list(range(i*8,i*8+8)),versions=['x']) for i in range(8)]
        ssh.gpu_check(rows)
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
