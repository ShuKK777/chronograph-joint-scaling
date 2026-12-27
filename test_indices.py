"""CPU only. No real-data fitting, including during preflight."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
import pandas as pd
import markets as m
import index_protocol as ix
from build_indices import asof,intervals,dow
import pooled
import market_report as report


def mock_data(root):
    rng=np.random.default_rng(123)
    dates=pd.bdate_range('2021-05-01','2022-01-11').strftime('%Y-%m-%d').values.astype(str)
    for i,group in enumerate(ix.GROUPS):
        folder=root/group[0]
        folder.mkdir()
        n=m.BASE[i]+i
        members=np.ones((len(dates),n),bool)
        if i:
            members[::2,-1]=False
        prior=asof(members)
        ranked=np.where(prior,np.arange(n),-1).astype('i')
        price=rng.uniform(99,101,prior.shape).astype('f')
        data=dict(dates=dates,ranked=ranked,X=rng.normal(size=(*prior.shape,22)).astype('f'),
                  risk=np.full(prior.shape,.0004,'f'),terminal=np.zeros_like(prior))
        for key in ('open','close'):
            data[key+'_quote']=price if key=='open' else 200-price
            data[key+'_allowed']=np.ones((*prior.shape,2),bool)
        data[group[0]]=members
        for k in group[1:]:
            if k in ix.TRANSFER:
                # Distinct axes catch accidental indexing with parent IDs.
                (root/k).mkdir()
                mbr=np.ones((len(dates)-7,65),bool)
                mbr[::2,-1]=False
                q=rng.uniform(99,101,mbr.shape).astype('f')
                t=dict(dates=dates[7:],ranked=np.where(asof(mbr),np.arange(65),-1).astype('i'),
                       X=rng.normal(size=(*mbr.shape,22)).astype('f'),
                       risk=np.full(mbr.shape,.0004,'f'),terminal=np.zeros_like(mbr),**{k:mbr})
                for kind in ('open','close'):
                    t[kind+'_quote']=q
                    t[kind+'_allowed']=np.ones((*mbr.shape,2),bool)
                for key,val in t.items():
                    np.save(root/k/(key+'.npy'),val)
                continue
            data[k]=np.broadcast_to(np.arange(n)<dict(csi300=300,csi500=500,dow30=30)[k],prior.shape)
        for k,v in data.items():
            np.save(folder/(k+'.npy'),v)


class Integrity(unittest.TestCase):
    def test_endpoints(self):
        d=np.array(['2014-01-01','2014-01-02','2014-01-03'])
        r=[('x',d[0],d[1])]
        self.assertEqual(intervals(d,r,True),[{'x'},{'x'},set()])
        self.assertEqual(intervals(d,r,False),[{'x'},set(),set()])
        self.assertRaises(ValueError,intervals,d,r+r,False)
        before,after=dow(['2024-11-07','2024-11-08'])
        self.assertEqual(after-before,{'NVDA','SHW'})
        self.assertEqual(before-after,{'INTC','DOW'})

    def test_locks(self):
        q=np.array([9.,10.,np.nan,np.nan,1.,1.])[:,None]
        members=np.array([1,1,0,0,0,0],bool)[:,None]
        e=ix.settlements(q,np.zeros_like(members),members,True)
        self.assertFalse(e.any())
        r=ix.mark_returns(q,q,e)
        np.testing.assert_allclose(r[:3,0],[0.,0.,-.9])
        e=ix.settlements(q,np.zeros_like(members),members,True,2)
        np.testing.assert_array_equal(np.flatnonzero(e),[3])
        self.assertEqual(ix.mark_returns(q,q,e,True)[1,0],-1.)
        self.assertEqual(ix.mark_returns(q,q,e)[1,0],0.)
        _,mask=ix.label(q,np.zeros_like(q,int))
        self.assertFalse(mask[:3].any())

    @unittest.skipUnless(m.INDEX,'requires JSTUDY=indices or indices_close')
    def test_joint(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            mock_data(root)
            panels=pooled.Panels(root,'cpu')
            self.assertEqual(len(panels.eval),7)
            self.assertEqual(len(panels.by_id),2)
            for name in ix.TRANSFER:
                self.assertFalse(hasattr(panels.eval[name],'sample'))
                self.assertEqual(panels.eval[name].pool.shape[1],65)
            self.assertEqual(m.TOTAL,1680)
            self.assertEqual(len({j.key for j in m.jobs()}),42)
            for job in m.jobs()[:7]:
                src,day,col=m.schedule(job,panels.tables,42,2022,64)
                self.assertEqual(col.shape,(64,32,32))
                self.assertTrue((np.diff(np.sort(col),axis=2)>0).all())
                for i in job.sources:
                    p=panels.tables[i]
                    t=day[src==i]
                    self.assertTrue((p['time'][1][t+21]<pd.Timestamp('2022-01-01',tz='UTC').value).all())
                    self.assertTrue((p['ranked'][t[:,:,None],col[src==i]]>=0).all())
                if job.mode=='pool':
                    self.assertEqual(src.sum(),32)
                if job.mode=='adapt':
                    self.assertTrue((src[32:]==job.targets[0]).all())
            pair=m.Job('1x64','pool',(0,1))
            rec=pooled.run(panels,pair,42,2022,None,root,steps=2)
            self.assertEqual(rec['points']['s2']['mix'],[1,1])
            keys={j.key for j in m.jobs()}
            for name in ix.INDEX_BOOKS:
                for _,paths in report.comparisons(name):
                    self.assertTrue(all(path.split('/')[0] in keys for path in paths))
                z=np.load(root/('s2_'+name+'.npy'))
                a=report.test_panel(root,name)
                days=pooled.annual(a['dates'],2022)
                self.assertTrue((z[a['pool'][days]<0]==0).all())
                t=ix.make_market(a,days)
                u=ix.evaluate(t,z)
                v=ix.evaluate(t,z,a['y'][days,:,0],a['mask'][days,:,0])
                self.assertAlmostEqual(u,v[:,0].mean())
                self.assertTrue(np.isfinite(v).all())

    @unittest.skipUnless(m.INDEX,'requires an index profile')
    def test_continuous_oof(self):
        from unittest.mock import patch
        rng=np.random.default_rng(77)
        d=pd.bdate_range('2018-01-01','2026-12-18')[::10].strftime('%Y-%m-%d').values.astype(str)
        pool=np.broadcast_to(np.arange(30),(len(d),30))
        a=dict(dates=d,pool=pool,cap=.05,allowed=np.ones((*pool.shape,2),bool),
               risk=np.full(pool.shape,.0004),flags=np.zeros_like(pool,bool),
               mask=np.ones((*pool.shape,1),bool),y=rng.normal(size=(*pool.shape,1)))
        a['pnl']=rng.normal(0,.01,size=pool.shape)
        a['stress']=a['pnl'].copy()
        a['flags'][-5,0]=True
        a['stress'][-7,0]=-1.
        job=m.Job('1x64','pool',(0,1))
        name='dow30'
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            records={}
            for year in job.years:
                folder=root/'42'/job.key/str(year)
                folder.mkdir(parents=True)
                pts={}
                for tag in report.TAGS:
                    z=rng.normal(size=(len(pooled.annual(d,year)),30))
                    np.save(folder/(tag+'_dow30.npy'),z)
                    pts[tag]=dict(geometry={name:{}},gradient={},mix=[32,32],steps=64,seconds=10)
                records[job.key,year]=dict(params=1,points=pts)
            with patch.object(report,'jobs',return_value=[job]):
                report.score_target(root,42,name,a,records)
            with np.load(root/'42/dow30.npz') as s:
                for tag in ('selected','zero_recovery','s2048'):
                    self.assertTrue(np.isfinite(s[job.key+'/'+tag]).all())
                self.assertEqual(len(s['dates']),len(report.folds(d)[1]))

class Manifest(unittest.TestCase):
    def test_local_only(self):
        from fetch import entries, MANIFEST
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            p=root/MANIFEST
            valid=''.join('a'*64+'  mock/file_'+str(i)+'\n' for i in range(109))
            valid=valid.replace('mock/file_107','csi1000/x').replace('mock/file_108','sp1000/x')
            p.write_text(valid)
            self.assertEqual(len(entries(root)),109)
            for bad in ('../outside','/absolute','mock/file_1','./nested'):
                p.write_text(valid.replace('mock/file_0',bad))
                self.assertRaises(ValueError,entries,root)
