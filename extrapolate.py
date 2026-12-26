"""Hold out the largest scale in turn. Input is the frozen analysis yearly.csv."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

POWERS=(.05,.1,.2,.35,.5,.75,1.,1.5,2.)
BUDGET=['s128','s256','s512','s1024','s2048']

def curves(y,k,axis):
    subset=y[(y.method=='h1')&y.budget.isin(BUDGET)&(y.k==k)&y.sampler.isin(['recent','spread'])].copy()
    subset['T']=subset.budget.str[1:].astype(int)
    if axis=='params':
        subset=subset[subset.arch!='4x512r']
    keys=['year','sampler']+[x for x in ('n','T','arch') if x!=('arch' if axis=='params' else axis)]
    assert subset.groupby(keys+[axis]).size().eq(8).all()
    df=subset.pivot_table(index=keys,columns=axis,values='U',aggfunc='mean').sort_index(axis=1)
    assert df.shape[1]==(4 if axis=='n' else 5) and df.notna().all().all()
    return df

def fit(x,y,p):
    """Fit smaller scales only. Columns are ascending, including withheld point."""
    z=np.log(x/x[0])
    if p:
        z=1-np.exp(-p*z)
    z=z-z[:-1].mean()
    offset=y[:,:-1].mean(axis=1)
    slope=(y[:,:-1]@z[:-1])/(z[:-1]@z[:-1])
    if p:
        slope=slope.clip(min=0.)
    return offset[:,None]+slope[:,None]*z,slope

def estimate(df):
    x=df.columns.to_numpy(float)
    y=df.to_numpy()
    early=df.index.get_level_values('year')<2025
    def mse(p):
        pred,_=fit(x,y[early],p)
        return np.mean((pred[:,:-1]-y[early,:-1])**2)
    p=min(POWERS,key=mse)
    estimates=df.index.to_frame(index=False)
    pred,slope=fit(x,y,p)
    estimates['p']=p
    estimates['power']=pred[:,-1]
    estimates['flat_slope']=slope==0
    estimates['last']=y[:,-2]
    estimates['average']=y[:,:-1].mean(1)
    estimates['loglinear']=fit(x,y,None)[0][:,-1]
    estimates['actual']=y[:,-1]
    estimates['diff']=y[:,-1]-y[:,-2]
    estimates['increasing']=(np.diff(y)>0).all(1)
    estimates['adjacent_positive']=(np.diff(y)>0).mean(1)
    estimates['endpoint_gain']=y[:,-1]-y[:,0]
    return estimates

def run(root,out):
    yearly=pd.read_csv(root/'yearly.csv')
    rows,detail=[],[]
    for k in [1,4]:
        for axis in ['n','params','T']:
            est=estimate(curves(yearly,k,axis))
            detail.append(est.assign(k=k,axis=axis))
            for year in (2025,2026,'both'):
                s=est[est.year>=2025] if year=='both' else est[est.year==year]
                row=dict(k=k,axis=axis,year=year,p=s.p.iloc[0],curves=len(s),
                         rising=s.increasing.mean(),pos=s.adjacent_positive.mean(),
                         zero=s.flat_slope.mean(),gain=s.endpoint_gain.mean(),last_gain=s['diff'].mean())
                for m in ('power','last','average','loglinear'):
                    err=s[m]-s.actual
                    row[m+'_mae']=err.abs().mean()
                    row[m+'_rmse']=np.sqrt((err**2).mean())
                rows.append(row)
    pd.concat(detail).to_csv(out/'extrapolation_detail.csv',index=False)
    pd.DataFrame(rows).to_csv(out/'extrapolation.csv',index=False)
if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]))
