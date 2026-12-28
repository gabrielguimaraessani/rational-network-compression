"""Replay test metrics of saved rank-8, -16 and -24 float32 arrays in float64."""
from panel import P,D,X,B,dist
import pandas as pd
import numpy as np
def run(x,models):
    assert all(models[k].dtype==np.float32 for k in models)
    m={k:models[k].astype(float) for k in models}
    if 'W' in m:t=.5*(x@m['W']+m['b'])
    else:t=x@m['A']@m['B']+m['b']
    q=m['Q']
    h=sum(c[None,:]*t**k for k,c in enumerate(q.T))/(1+t*t)**(q.shape[1]//2)
    return h@m['V']+m['d']
if __name__=='__main__':
    assert __debug__
    panel=pd.read_csv(P/'panel.csv')
    seen=set()
    for r in panel.itertuples():
        if not r.input_rank or r.method not in ('joint3','joint4') or r.output!='10':continue
        path=P/'models'/f'{r.model}_r{r.input_rank}_{r.method}.npz'
        seen.add(path)
        with np.load(D/(r.model+'.npz')) as original,np.load(path) as reduced:
            assert reduced['A'].shape[1]==r.input_rank
            assert sum(reduced[k].size for k in reduced)==r.slots
            p=run(X[B],reduced);y=run(X[B],original)
            assert abs(dist(p-y)-r.stored32_rmse)<1.e-11
            assert ((p.argmax(1)!=y.argmax(1)).sum()==r.stored32_flips)
    assert len(seen)==120 and seen==set((P/'models').glob('*.npz'))
    print('Verified 120 saved model variants on 360 held-out images each.')
