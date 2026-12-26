"""CPU invariants only. No real-market evaluation and no optimizer updates."""
import json
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
import torch
import matrix as mx
from matrix import Spec
import training as tr
import score
import analysis as an
import fit
import plan

def calendar(days=244):
    return np.array([f'{y}-{i:03d}' for y in range(2010,2027) for i in range(days)])

class TestJoint(TestCase):
    def setUp(self):
        self.dates=calendar()
        self.rng=np.random.default_rng(172)
        self.state=self.rng.normal(size=(len(self.dates),4))

    def test_matrix(self):
        cells=mx.grid()
        self.assertEqual(len(mx.SEEDS),8)
        self.assertEqual(len(cells),len({c.key for c in cells}))
        self.assertEqual(len(cells),177)
        self.assertEqual(sum(len(c.years) for c in cells)*len(mx.SEEDS),8472)
        for c in cells:
            self.assertIn(Spec(c.arch,c.n,c.sampler,1),cells)
            self.assertEqual(c.net.residual,c.arch.endswith('r'))
        self.assertEqual(len(list(an.keys())),1822)
        for c in cells:
            self.assertIn(2022,c.years)
            if c.blend:
                self.assertEqual(c.years,mx.FOLDS)
        self.assertEqual(len({Path(m.__file__).parent for m in (plan,fit,mx.design)}),1)

    def test_folds(self):
        splits,days=score.folds(self.dates)
        np.testing.assert_array_equal(days,np.arange(mx.cut(self.dates,2023),len(self.dates)-2))
        for y,(train,val,test) in splits.items():
            self.assertLess(train[-1]+2,val[0])
            self.assertLess(val[-1]+2,test[0])
            self.assertLess(test[-1]+2,len(self.dates))
            self.assertEqual(train[0],mx.cut(self.dates,y-4))

    def test_causality_and_exposure(self):
        for y in mx.FOLDS:
            stop=mx.cut(self.dates,y)-21
            changed=self.state.copy()
            changed[stop:]=1.e10
            for s in (*mx.SAMPLERS,*mx.MATCHED):
                for n in mx.SIZES:
                    c=Spec(n=n,sampler=s)
                    a=mx.choose_days(self.dates,self.state,y,c,42)
                    b=mx.choose_days(self.dates,changed,y,c,42)
                    np.testing.assert_array_equal(a,b)
                    self.assertEqual(len(np.unique(a)),n)
                    self.assertTrue((np.diff(a)>0).all() and a[-1]<stop)
                    if s in mx.MATCHED:
                        self.assertEqual(mx.input_count(a),n+95)
                        self.assertEqual(a[-1],stop-1)
                    if s in mx.SAMPLERS and n==700:
                        np.testing.assert_array_equal(a,plan.select(self.dates,self.state,y,s,42))
                    if s=='recent':
                        self.assertEqual(mx.input_count(a),n+19)
                        np.testing.assert_array_equal(a,np.arange(stop-n,stop))
        with self.assertRaises(ValueError):
            mx.choose_days(self.dates,self.state,2018,Spec(n=2000,sampler='recent'),42)

    def test_paired_permutations(self):
        for n in mx.SIZES:
            recent=mx.choose_days(self.dates,self.state,2023,Spec(n=n,sampler='recent'),101)
            spread=mx.choose_days(self.dates,self.state,2023,Spec(n=n,sampler='spread'),101)
            batches=mx.stream(spread,101)
            self.assertEqual(batches.shape,(2048,32))
            np.testing.assert_array_equal(np.searchsorted(spread,batches),
                                          np.searchsorted(recent,mx.stream(recent,101)))
            np.testing.assert_array_equal(batches[:256],mx.design.draws(spread,101))
            np.testing.assert_array_equal(np.sort(batches.ravel()[:n*8]),np.repeat(spread,8))

    def test_guard_and_alias(self):
        self.assertEqual(tr.clock_index([1.,2.,3.],2.),2)
        self.assertEqual(tr.clock_index([1.,2.,3.],2.1),2)
        for cap in (.5,4.):
            with self.assertRaises(ValueError):
                tr.clock_index([1.,2.,3.],cap)
        self.assertEqual(tr.pass_boundary(700),(175,0))
        self.assertEqual(tr.pass_boundary(3785),(946,8))

    def test_clock_and_terminal_branch_without_training(self):
        class Fake:
            x=torch.zeros(1,3)
        # Replace both gradient calculation and the optimizer step with a counter.
        def tick(p,net,opt,j):
            del p,opt
            with torch.no_grad():
                net.head[-1].bias.fill_(int(j[-1]))
            return len(j)/32,0.
        idx=np.arange(2048*32).reshape(-1,32)
        with patch.object(tr,'step',tick),patch.object(tr,'derivatives',return_value=None), \
             patch.object(torch.cuda,'synchronize'),patch.object(torch.cuda,'reset_peak_memory_stats'), \
             patch.object(torch.cuda,'max_memory_allocated',return_value=0):
            _,points,meta,_,_=tr.capture(Fake(),Spec('1x64',k=1),42,idx,3785,130.25)
        for name,draw in [('clock',4160),('pass8',30280),('s256',8192),('s2048',65536)]:
            count,t,s=points[name]
            self.assertEqual(draw,count)
            self.assertEqual(t,draw/32)
            self.assertEqual(s['head.3.bias'].item(),draw-1)
        self.assertEqual(meta['partial_time'],.25)

    def test_h1_and_multitask(self):
        torch.manual_seed(33)
        x=torch.randn(2,9,5,3)
        y=torch.randn(2,9,64)
        ok=torch.rand_like(y)>.1
        for k in (1,4,64):
            net=fit.Net(3,Spec(k=k).net)
            opt=tr.optimizer(net)
            self.assertEqual(opt.param_groups[0]['lr'],.001)
            h=fit.loss(net,x,y,ok)
            alt=y.clone()
            alt[...,k:]=1.e5
            torch.testing.assert_close(h,fit.loss(net,x,alt,ok))
            self.assertEqual(net(x)[0].shape[-1],k)
            self.assertTrue(torch.isfinite(h))
        self.assertEqual(sum(p.numel() for p in fit.Net(25,Spec().net).parameters()),219012)

    def test_audit_rejects_changed_schedule(self):
        a=dict(dates=self.dates,state=self.state)
        c=Spec(n=1000,sampler='spread')
        y=2023
        days=mx.choose_days(self.dates,self.state,y,c,42)
        batches=mx.stream(days,42)
        counts={f's{i}':i*32 for i in mx.STEPS}
        counts.update(pass8=8000,clock=256*32)
        points={}
        for tag,n in counts.items():
            seen=np.unique(batches.ravel()[:n])
            points[tag]=dict(draws=n,seconds=n/32,file=tag,steps=n//32,unique=len(seen),input_days=mx.input_count(seen))
        with TemporaryDirectory() as d:
            p=Path(d)
            (p/'record.json').write_text(json.dumps(dict(cell=c.key,seed=42,year=y,n=1000,cap=256,
                partial_time=0,points=points)))
            def save():
                np.savez(p/'audit.npz',eligible=days,pred=mx.annual(self.dates,y),batches=batches,
                         seconds=np.arange(1,2049),losses=np.zeros(2048),
                         probe=mx.train_days(self.dates,y,'all')[-32:].reshape(8,4))
            save()
            score.check(a,c,42,y,p,{y:256})
            batches[0,0]=mx.cut(self.dates,y)
            save()
            with self.assertRaises(AssertionError):
                score.check(a,c,42,y,p,{y:256})

    def test_paths_are_stitched_and_past_only(self):
        d=calendar(10)
        n=60
        ids=np.tile(np.arange(n),(len(d),1))
        a=dict(dates=d,pool=ids,execution=np.ones((*ids.shape,2),bool),risk=np.full(ids.shape,.0004),
               pnl=self.rng.normal(scale=.01,size=ids.shape),y=self.rng.normal(size=(*ids.shape,1)),
               mask=np.ones((*ids.shape,1),bool))
        splits,days=score.folds(d)
        z=self.rng.normal(size=(*ids.shape,4)).astype('f')
        def run():
            vm={y:score.market(a,v) for y,(_,v,_) in splits.items()}
            tm=score.market(a,days)
            with patch.object(score,'load',return_value=z):
                return score.paths(a,Spec(),None,None,splits,vm,tm,days)
        paths,hist=run()
        chosen=[r for r in hist if r['selected']]
        self.assertTrue(all(r['budget']=='s128' for r in chosen))
        np.testing.assert_array_equal(paths[Spec().key+'/s128/h1'],paths[Spec().key+'/selected/h1'])
        full=score.book(score.market(a,days),mx.SCALE*score.standard(z[days,:,0].astype(float)),
                        a['y'][days,:,0],a['mask'][days,:,0])
        np.testing.assert_allclose(paths[Spec().key+'/s128/h1'],full)
        test=splits[2026][2]
        a['pnl'][test]*=-1
        a['y'][test]+=100
        z[test]*=-1
        _,new=run()
        self.assertEqual(hist,new)

    def test_interactions(self):
        specs=an.contrasts()
        self.assertEqual(sum(p for p,_ in specs.values()),10)
        available=set(an.keys())
        for _,v in specs.values():
            self.assertTrue(set(v)<=available)
            self.assertAlmostEqual(sum(v.values()),0.)
        key=an.arm('4x512',2000,'recent',4,'s2048')
        other=an.arm('4x512',1000,'recent',4,'s2048')
        terms=specs['ABC_4x512_1x64_k4'][1]
        self.assertEqual(terms[key],.5)
        self.assertEqual(terms[other],-.5)
        self.assertEqual(len(terms),16)
        values={k:np.zeros((2,40)) for k in available}
        values[key][:]=6.
        values[other][:]=2.
        table=an.inference(values,calendar(10)[-40:],reps=30).set_index('name')
        self.assertAlmostEqual(table.loc['ABC_4x512_1x64_k4','delta'],2.)
        self.assertTrue(table.loc[table.primary,'family_lo20'].notna().all())

    def test_capacity_choice_no_test_data(self):
        rows=[]
        for i,arch in enumerate(mx.ARCHS):
            rows.append(dict(seed=42,cell=arch,budget='s256',year=2023,k=4,n=1000,
                             sampler='spread',arch=arch,seconds=25,params=100+i,
                             val_h1=1 if i in (2,4) else 0))
        frame=pd.DataFrame(rows)
        chosen=an.capacity_choices(frame,frame)
        self.assertEqual(chosen.arch.tolist(),[mx.ARCHS[2]])

    def test_end_to_end_summary_on_artificial_paths(self):
        # Small in-memory grid, with the same filenames, shapes and selectors as the launch.
        cells=[Spec(),Spec(k=1),Spec(k=64)]
        d=calendar(10)
        _,test=score.folds(d)
        term={an.arm('2x128'):1,an.arm('2x128',k=1):-1}
        with TemporaryDirectory() as tmp,patch.object(an,'grid',return_value=cells), \
             patch.object(an,'SEEDS',(42,101)),patch.object(an,'ARCHS',('2x128',)), \
             patch.object(an,'SIZES',()),patch.object(an,'panel',return_value=dict(dates=d)), \
             patch.object(an,'contrasts',return_value={'toy':(True,term)}):
            root=Path(tmp)
            for seed in an.SEEDS:
                folder=root/str(seed)
                folder.mkdir()
                daily={'dates':d[test]}
                for key in an.keys():
                    daily[key]=self.rng.normal(size=(len(test),5))
                np.savez(folder/'daily.npz',**daily)
                g,sel=[],[]
                for c in cells:
                    for y in mx.YEARS:
                        for b in mx.TAGS:
                            row=dict(seed=seed,cell=c.key,year=y,budget=b)
                            sel.append(dict(**row,val_h1=1.,selected=b=='s128'))
                            g.append(dict(**row,n=c.n,k=c.k,sampler=c.sampler,arch=c.arch,
                                          seconds=3.,params=42,hidden_rank=4))
                pd.DataFrame(g).to_csv(folder/'geometry.csv',index=False)
                (folder/'selection.json').write_text(json.dumps(sel))
            an.collect(root,reps=40)
            self.assertEqual(len(pd.read_csv(root/'summary.csv')),len(list(an.keys())))
            self.assertTrue((root/'REPORT.md').is_file())
