import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import numpy as np
import torch
import pandas as pd
import markets as m
import pooled
import market_report as rep
from prepare_markets import bank, h1

def fake_data(root):
    rng=np.random.default_rng(12)
    dates=pd.bdate_range('2018-01-01','2026-02-10',freq='4B').values.astype('datetime64[D]').astype(str)
    for i,market in enumerate(m.NAMES):
        path=root/market
        path.mkdir()
        n=90
        shape=(len(dates),n)
        pool=np.broadcast_to(np.arange(n,dtype='i'),shape)
        ranked=np.broadcast_to(np.arange(max(m.SIZES[i]),dtype='i')%n,(len(dates),max(m.SIZES[i])))
        y=rng.normal(0,.01,shape).astype('f')
        arrays=dict(pool=pool,ranked=ranked,dates=dates,wide_y=y[:,ranked[0]],wide_mask=ranked>=0,
                  X=rng.normal(size=(*shape,25 if not i else 22)).astype('f'),
                  y=y[...,None],mask=(pool>=0)[...,None],execution=np.ones((*shape,2),bool),
                  pnl=y,risk=np.full(shape,.0004,'f'))
        if not i:
            arrays.update(hs300=pool,hs300_y=y,hs300_mask=pool>=0)
        for k,x in arrays.items():
            np.save(path/(k+'.npy'),x)

class Markets(TestCase):
    def test_foreign_time_and_maturity(self):
        d=np.array(['2024-01-24','2024-07-24'])
        cn=m.calendars(d,0)
        us=m.calendars(d,1)
        self.assertEqual(((us[0]-cn[0])//3600000000000).tolist(),[14,13])
        self.assertTrue((cn[0]<us[1]).all())
        d=pd.bdate_range('2021-01-01','2024-01-31').values.astype('datetime64[D]').astype(str)
        t=m.calendars(d,1)
        before=m.eligible(t,2024)
        exit_time=t[1][before[-1]+21]
        self.assertLess(exit_time,pd.Timestamp('2024-01-01',tz='UTC').value)
        t[1][before[-1]+21]=pd.Timestamp('2024-01-01',tz='UTC').value
        self.assertEqual(m.eligible(t,2024)[-1],before[-2])

    def test_schedule_and_budget(self):
        d=pd.bdate_range('2018-01-01','2025-01-01').values.astype('datetime64[D]').astype(str)
        tables=[dict(time=m.calendars(d,i),ranked=np.ones((len(d),2),'i')) for i in range(3)]
        tables[0]['ranked'][:500,-1]=-1
        rng={}
        for job in m.jobs():
            self.assertEqual(len(m.jobs()),len({x.key for x in m.jobs()}))
            if job.arch!=m.ARCH[0]:
                continue
            src,b,c=m.schedule(job,tables,42,2024,64)
            self.assertEqual(b.shape,c.shape)
            self.assertTrue((np.diff(np.sort(c),axis=1)>0).all())
            if job.mode=='deep':
                self.assertGreaterEqual(b.min(),500)
                if 'date' in rng:
                    np.testing.assert_array_equal(b,rng['date'])
                rng['date']=b
            for i in job.sources:
                self.assertLess(c[src==i].max(),m.BASE[i] if job.mode=='thin' else job.size or m.BASE[i])
                self.assertLess(d[b[src==i].max()+21],'2024-01-01')
        base=m.Job('1x64','pool',(0,1,2))
        adapt=m.Job('1x64','adapt',(1,))
        a,b=[m.schedule(j,tables,42,2024,64) for j in (base,adapt)]
        for x,y in zip(a,b):
            np.testing.assert_array_equal(x[:32],y[:32])
        self.assertTrue((b[0][32:]==1).all())
        self.assertLessEqual(np.ptp(np.bincount(a[0])),1)

    def test_labels(self):
        op=np.arange(1,61,dtype='f').reshape(30,2)
        ids=np.ones((30,1),'i')
        ids[3]=-1
        y,ok=h1(op,ids)
        z,mask=bank(op[1:22,1][None,:])
        self.assertEqual(y[0,0],z[0,0])
        self.assertFalse(ok[3,0])
        self.assertFalse(ok[-2:].any())

    def test_pooled_cpu(self):
        # Synthetic-only training, prediction and book. No market data read.
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            fake_data(root)
            p=pooled.Panels(root,'cpu')
            job=m.Job('1x64','pool',(0,1,2))
            for variant in [job,m.Job('1x64','width',(0,),200),m.Job('1x64','adapt',(0,))]:
                rec=pooled.run(p,variant,42,2024,None,root,steps=4)
                self.assertEqual(rec['points']['s4']['steps'],4)
                self.assertEqual(sum(rec['points']['s4']['mix']),4)
                self.assertGreater(rec['points']['s4']['geometry']['cn']['rank'],0)
            # Feed artificial annual predictions through past-only step selection.
            (root/'42').mkdir()
            a=rep.test_panel(root,'cn')
            recs={}
            for year in job.years:
                folder=root/'42'/job.key/str(year)
                folder.mkdir(parents=True)
                n=len(pooled.annual(a['dates'],year))
                for tag in rep.TAGS:
                    np.save(folder/(tag+'_cn.npy'),np.ones((n,90),'f'))
                recs[job.key,year]=dict(params=42,points={k:rec['points']['s4'] for k in rep.TAGS})
            with patch.object(rep,'jobs',return_value=[job]):
                rep.score_target(root,42,'cn',a,recs)
            with np.load(root/'42/cn.npz') as z:
                self.assertTrue(np.isfinite(z[job.key+'/selected']).all())

    def test_interactions(self):
        for name in rep.BOOKS:
            keys={j.key for j in m.jobs() if name in pooled.books(j)}
            dates=np.repeat(np.array(['2023','2024','2025','2026']),20)
            data={}
            for row,terms in rep.comparisons(name):
                for key in terms:
                    self.assertIn(key.split('/')[0],keys)
                    data[key]=np.ones((8,len(dates)))
            data['4x512_pool_0-1-2_0/s2048']*=3
            frame=rep.infer(name,data,dates,128)
            self.assertEqual(frame.primary.sum(),3)
            self.assertEqual(frame[frame.primary & (frame.effect=='joint')].interaction.iloc[0],2.)

    def test_replay_detects_bad_schedule(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            fake_data(root)
            tables=m.tables(root)
            seed,year=42,2025
            job=m.Job('1x64','pool',(0,1,2))
            folder=root/str(seed)/job.key/str(year)
            folder.mkdir(parents=True)
            timing=root/'timing/0/42'
            timing.mkdir(parents=True)
            (timing/'2025.json').write_text(json.dumps({'cap':128.5}))
            src,b,c=m.schedule(job,tables,seed,year)
            rec=dict(cell=job.key,seed=seed,year=year,targets=pooled.books(job),cap=128.5,shard=0,points={})
            for tag in rep.TAGS:
                n=int(tag[1:]) if tag!='clock' else 128
                rec['points'][tag]=dict(steps=n,seconds=n,mix=np.bincount(src[:n],minlength=3).tolist())
            (folder/'record.json').write_text(json.dumps(rec))
            def save():
                np.savez(folder/'audit.npz',src=src,batch=b,cols=c,seconds=np.arange(1,2049),losses=np.zeros(2048))
            save()
            stats=rep.verify(root,seed,job,year,tables)['points']['s2048']['coverage']
            self.assertEqual(stats['cn_assets'],90)
            b[0,0]+=1
            save()
            with self.assertRaises(AssertionError):
                rep.verify(root,seed,job,year,tables)

    def test_aggregate_all_markets(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            for seed in [42,101]:
                p=root/str(seed)
                p.mkdir()
                for name in rep.BOOKS:
                    data={k:np.ones((12,5)) for _,terms in rep.comparisons(name) for k in terms}
                    dates=np.repeat(np.array([str(y)+'-01-02' for y in rep.YEARS]),3)
                    np.savez(p/(name+'.npz'),dates=dates,**data)
                    pd.DataFrame([dict(seed=seed)]).to_csv(p/(name+'.csv'),index=False)
            with patch.object(rep,'SEEDS',(42,101)):
                rep.collect(root,reps=50)
            df=pd.read_csv(root/'contrasts.csv')
            self.assertEqual(sum(df.primary),12)
            self.assertEqual(set(df.market),set(rep.BOOKS))
            self.assertTrue((df.interaction==0).all())
