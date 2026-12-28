"""Compile then benchmark on the local Linux host, or replay archived accuracy only."""
import ctypes as ct,os,sys,time,subprocess,json
import numpy as np,pandas as pd
from sklearn.datasets import load_digits
from pathlib import Path
P=Path(__file__).resolve().parent
D=P.parent/'data';M=P.parent/'bench'/'models'
OPT=['-std=c++17','-O3','-march=native','-ffp-contract=fast','-fopenmp-simd','-fPIC','-shared']
subprocess.run(['g++',*OPT,str(P/'kernel.cpp'),'-o',str(P/'kernel.so')],check=True)
fn=ct.CDLL(str(P/'kernel.so')).run
fn.restype=None;fn.argtypes=[ct.c_int]*5+[np.ctypeslib.ndpointer(dtype=np.float32,flags='C_CONTIGUOUS')]*8
def pack(x):return np.ascontiguousarray(x,dtype=np.float32)
test=np.load(D/'indices.npz')['test']
X=pack(load_digits().data[test]/16)
def info():
    try:
        cores=sorted(os.sched_getaffinity(0));os.sched_setaffinity(0,{cores[len(cores)//2]})
        cpu=sorted(os.sched_getaffinity(0))
    except (AttributeError,OSError):cpu=None
    return dict(cpu=next((s.split(':')[1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines() if s.startswith('model name')),'unknown'),affinity=cpu,compiler=subprocess.check_output(['g++','--version'],text=True).splitlines()[0],flags=OPT,rounds=11,reps=12,seed=int(os.environ.get('TIMING_SEED','432')))
def load(file,r):
    z=np.load(file)
    if r:A,B,b=z['A'],z['B'],z['b']
    else:A,B,b=z['W']/2,np.zeros(1),z['b']/2
    V,Q,d=z['V'],z['Q'],z['d']
    n=len(b)
    assert n in (32,48,64,96,128) and V.shape==(n,10) and Q.shape in ((n,6),(n,8))
    assert A.shape==(64,r or n) and ((B.shape==(r,n)) if r else Q.shape[1]==8)
    assert b.shape==(n,) and d.shape==(10,)
    out=np.empty((len(X),10),np.float32)
    args=[Q.shape[1]//2,r,n,len(X)]
    args2=[X,out,*map(pack,[A,B,b,Q.T,V.T,d])]
    def run(reps):
        fn(*args,reps,*args2)
    run(1)
    # Reference from stored coefficients and independently evaluated ascending powers.
    t=X.astype(float)@A
    if r:t=t@B
    t+=b
    ref=sum(t**k*Q[:,k] for k in range(Q.shape[1]))/(1+t*t)**args[0]@V+d
    drift=np.max(abs(out-ref))
    assert np.isfinite(out).all() and drift<.005,drift
    return run,out,ref,n,drift
def main():
    assert __debug__
    config=info();rng=np.random.default_rng(config['seed']);log=[];accuracy=[]
    names=sorted(D.glob('base*.npz'))
    assert len(names)==20
    for i in rng.permutation(len(names)):
        f=names[i]
        options=[('original',0,4,load(f,0))]+[(f'r{r}_d{d}',r,d,load(M/(f.stem+f'_r{r}_joint{d}.npz'),r)) for r in (8,16,24) for d in (3,4)]
        target=options[0][3][2]
        for typ,r,d,(run,y,ref,n,gap) in options:
            run(3);err=y-target
            accuracy.append([f.stem,n,typ,r,d,(err**2).mean(),np.max(abs(err)),sum(y.argmax(1)!=target.argmax(1)),sum(abs(err).max(1)>.10),gap])
        if '--verify' in sys.argv:continue
        for it in range(config['rounds']):
            for j in rng.permutation(len(options)):
                typ,r,d,(run,out,ref,n,gap)=options[j];reps=config['reps']
                begin=time.perf_counter_ns();run(reps);ns=time.perf_counter_ns()-begin
                log.append([f.stem,n,typ,r,d,it,ns/(len(X)*reps),float(out.sum())])
    a=pd.DataFrame(accuracy,columns='model width type r d mse peak flips above010 drift'.split())
    print(a.groupby('type').agg({'mse':lambda s:s.mean()**.5,'peak':'max','flips':'sum','above010':'sum','drift':'max'}))
    if '--verify' in sys.argv:return
    p=pd.DataFrame(log,columns='model width type r d trial nanoseconds checksum'.split())
    t=p.pivot(index=['model','trial'],columns='type',values='nanoseconds')
    q=t.median(axis=0);u=t.groupby(level=0).median();v=u.rdiv(u.original,axis=0)
    print(v.describe().to_string())
    a.to_csv(P/'accuracy.csv',index=False);(P/'runs').mkdir(exist_ok=True);p.to_csv(P/'runs'/('run'+str(config['seed'])+'.csv'),index=False)
    (P/'runs'/('environment'+str(config['seed'])+'.json')).write_text(json.dumps(config,indent=2))
if __name__=='__main__':main()
