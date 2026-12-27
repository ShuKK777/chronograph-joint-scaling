"""Matched asset-date budgets. One local market per update, no cross-market feature join."""
import copy
import index_protocol as idx
from markets import INDEX,KIND
import time
import numpy as np
import torch
from matrix import Spec,annual,STEPS,WINDOW
from training import fit,optimizer,clock_index
from markets import NAMES,BASE,Job,load,tables,schedule,eligible

class Universe:
    def __init__(self,root,i,device):
        if INDEX:
            a=load(root,i,'dates X ranked '+KIND+'_quote')
            self.dates=a['dates']
            self.x=torch.tensor(a['X'],device=device)
            self.pool=self.ranked=torch.tensor(a['ranked'],device=device)
            y,m=idx.label(a[KIND+'_quote'],a['ranked'])
            self.y,self.m=[torch.as_tensor(x,device=device) for x in (y,m)]
            self.ret,self.valid=self.y[...,0],self.m[...,0]
            self.lag=torch.arange(1-WINDOW,1,device=device)
            self.padded=True
            return
        a=load(root,i,'dates X pool y mask ranked wide_y wide_mask')
        self.dates=a['dates']
        def tensor(k):
            return torch.tensor(a[k],device=device)
        x=tensor('X')
        self.x=x if i else x[...,[j for j in range(25) if j not in (16,17,21)]].contiguous()
        self.pool,self.y,self.m=map(tensor,('pool','y','mask'))
        self.ranked,self.ret,self.valid=map(tensor,('ranked','wide_y','wide_mask'))
        self.lag=torch.arange(1-WINDOW,1,device=device)

    def window(self,days,ids):
        return self.x[days[:,None,None]+self.lag,ids.long()[:,:,None]]

    def inputs(self,days):
        return self.window(days,self.pool[days].clamp_min(0))

    def sample(self,days,cols):
        ix=(days[:,None],cols if cols.ndim==2 else cols[None,:])
        return self.window(days,self.ranked[ix]),self.ret[ix][...,None],self.valid[ix][...,None]

class TransferPanel:
    # Independent security axis and calendar. No labels or training interface.
    padded=True

    def __init__(self,root,name,device):
        self.dates=idx.data(root,name,'dates')
        self.x=torch.tensor(idx.data(root,name,'X'),device=device)
        self.pool=torch.tensor(idx.ids_at(root,name),device=device)
        self.lag=torch.arange(1-WINDOW,1,device=device)

    def inputs(self,days):
        ids=self.pool[days].long().clamp_min(0)
        return self.x[days[:,None,None]+self.lag,ids[:,:,None]]


class Panels:
    def __init__(self,root,device='cuda'):
        self.device=device
        self.tables=tables(root)
        self.by_id=[Universe(root,i,device) for i in range(len(NAMES))]
        self.eval=dict(zip(NAMES,self.by_id))
        if INDEX:
            for i,group in enumerate(idx.GROUPS):
                for name in group[1:]:
                    if name in idx.TRANSFER:
                        self.eval[name]=TransferPanel(root,name,device)
                        continue
                    p=copy.copy(self.by_id[i])
                    p.pool=torch.tensor(idx.ids_at(root,name),device=device)
                    self.eval[name]=p
            return
        hs=copy.copy(self.by_id[0])
        hs.pool=torch.tensor(load(root,0,'hs300')['hs300'],device=device)
        self.eval['hs300']=hs

def books(job):
    if INDEX:
        return [name for i in job.targets for name in idx.GROUPS[i]]
    return [NAMES[i] for i in job.targets]+(['hs300'] if 0 in job.targets else [])

def backward(net,p,j,cols):
    net.zero_grad(set_to_none=True)
    loss=fit.loss(net,*p.sample(j,cols))
    loss.backward()
    return loss.detach()

def run(panels,job,seed,year,cap,folder,steps=2048):
    raw=schedule(job,panels.tables,seed,year,steps)
    src=raw[0]
    days,cols=[torch.as_tensor(x,dtype=torch.long,device=panels.device) for x in raw[1:]]
    torch.manual_seed(seed)
    model=fit.Net(22,Spec(job.arch,k=1).net).to(panels.device)
    opt=optimizer(model)
    backward(model,panels.by_id[src[0]],days[0],cols[0])
    cuda=days.is_cuda
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    times,losses,states=[],[],{}
    backup={k:torch.empty_like(v) for k,v in model.state_dict().items()}
    def save(tag,count,state):
        states[tag]=(count,{k:v.detach().cpu().clone() for k,v in state.items()})
    for t,i in enumerate(src):
        if cap and 'clock' not in states:
            for k,v in model.state_dict().items():
                backup[k].copy_(v)
        if cuda:
            torch.cuda.synchronize()
        start=time.perf_counter()
        loss=backward(model,panels.by_id[i],days[t],cols[t])
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if cuda:
            torch.cuda.synchronize()
        dt=time.perf_counter()-start
        times.append((times[-1] if times else 0.)+dt)
        losses.append(float(loss))
        if folder is None:
            continue
        if t+1 in STEPS or t+1==steps:
            save('s'+str(t+1),t+1,model.state_dict())
        if cap and 'clock' not in states and times[-1]>cap:
            if t<1:
                raise ValueError('Calibration shorter than one step')
            save('clock',t,backup)
    assert np.isfinite(losses).all()
    if folder is None:
        return times[-1]
    if cap:
        if times[-1]==cap:
            save('clock',steps,model.state_dict())
        assert clock_index(times,cap)==states['clock'][0]
    archive=np.savez_compressed if INDEX else np.savez
    archive(folder/'audit.npz',src=src,batch=raw[1],cols=raw[2].astype('uint16') if INDEX else raw[2],seconds=times,losses=losses)
    return predict(panels,job,model,seed,year,cap,folder,states,src,times)

def calibrate(panels,year,seed):
    return run(panels,Job('2x128','width',(0,),800),seed,year,None,None,256)

def predict(panels,job,model,seed,year,cap,folder,states,src,times):
    points={}
    for tag,(n,state) in states.items():
        model.load_state_dict(state)
        geo,grad={},{}
        for name in books(job):
            p=panels.eval[name]
            z,spectrum=fit.predict(model,p,annual(p.dates,year))
            np.save(folder/(tag+'_'+name+'.npy'),z[...,0])
            geo[name]=spectrum[-2]
            if name in NAMES:
                t=eligible(panels.tables[NAMES.index(name)]['time'],year)[-32:]
                grad[name]=fit.probe(model,p,t.reshape(8,4))
        points[tag]=dict(steps=n,seconds=times[n-1],mix=np.bincount(src[:n],minlength=len(NAMES)).tolist(),
                         geometry=geo,gradient=grad)
    return dict(cell=job.key,seed=seed,year=year,params=sum(x.numel() for x in model.parameters()),
                cap=cap,points=points,targets=books(job))
