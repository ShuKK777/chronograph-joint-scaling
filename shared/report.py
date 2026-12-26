import numpy as np

def intervals(x,primary,block,reps=5000):
    """x[date,contrast]. Common circular resampling, max-|t| over primary family."""
    n = len(x)
    rng = np.random.default_rng(717+block)
    samples = []
    for start in range(0,reps,128):
        count = min(128,reps-start)
        left = rng.integers(n,size=(count,(n+block-1)//block))
        ix = (left[:,:,None]+np.arange(block)).reshape(count,-1)[:,:n]%n
        counts = np.zeros((count,n))
        np.add.at(counts,(np.arange(count)[:,None],ix),1/n)
        samples.append(counts@x)
    boot = np.concatenate(samples)
    lo,hi = np.quantile(boot,[.025,.975],axis=0)
    mean = x.mean(0)
    sd = boot.std(0,ddof=1)
    stat = np.abs((boot-mean)/sd.clip(min=1e-12))
    q = np.quantile(stat[:,primary].max(1),.95)
    return lo,hi,np.where(primary,mean-q*sd,np.nan),np.where(primary,mean+q*sd,np.nan)

def metrics(x):
    u,r,a,t,i = x.T
    return dict(U=u.mean(),net_bp=r.mean()*1e4,active_bp=a.mean()*1e4,
                risk_bp=5e4*(a*a).mean(),turnover=t.mean(),IC=i.mean(),
                SR=np.sqrt(252)*r.mean()/max(1e-12,r.std(ddof=1)))
