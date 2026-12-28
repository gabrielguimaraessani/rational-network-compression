from pathlib import Path
import pandas as pd, numpy as np
P=Path(__file__).resolve().parent
frames=[pd.read_csv(P/'runs'/f'run{s}.csv').assign(seed=s) for s in (432,433,434)]
tab=pd.concat(frames,ignore_index=True)
assert len(tab)==20*7*33 and tab.groupby(['model','type']).size().eq(33).all()
assert (tab.nanoseconds>0).all()
t=tab.groupby(['model','type']).nanoseconds.median().unstack()
v=t.rdiv(t.original,axis=0)
def summary(s):return [s.quantile(x) for x in (.25,.5,.75)]+[int((s>1).sum())]
a=pd.read_csv(P/'accuracy.csv')
c=pd.read_csv(P.parent/'bench'/'summary.csv')
z=[]
for r in [8,16,24]:
 for d in [3,4]:
    key=f'r{r}_d{d}';u=a[a.type==key]
    w=c[(c.input_rank==r)&(c.output=='10')&(c.method=='joint'+str(d))].iloc[0]
    assert abs(w.stored32_rmse-np.sqrt(u.mse.mean()))<1.e-5 and u.drift.max()<1.e-3
    s=t[f'r{r}_d4']/t[key]
    z.append([key,r,d,w.saving_pct,w.slots,np.sqrt(u.mse.mean()),u.flips.sum(),u.above010.sum(),t[key].median(),*summary(v[key]),*summary(s)])
res=pd.DataFrame(z,columns='type rank d savings slots rmse flips above010 ns speed_q1 speed speed_q3 faster incremental_q1 incremental incremental_q3 incremental_faster'.split())
res.to_csv(P/'summary.csv',index=False)
print(res.round(5).to_string(index=False))
print('Base median of medians in ns',t.original.median())
print('Speeds by seed')
for sub in frames:
 t=sub.groupby(['model','type']).nanoseconds.median().unstack()
 print(t.rdiv(t.original,axis=0).median().round(4).to_dict())
