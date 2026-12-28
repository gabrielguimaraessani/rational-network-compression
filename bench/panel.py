"""Output rank, input rank and profile reduction on 20 related frozen networks."""
import os
for env in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[env]='1'
from pathlib import Path
import numpy as np
from scipy.linalg import solve
from sklearn.datasets import load_digits
import pandas as pd
from time import perf_counter
from itertools import combinations
P=Path(__file__).resolve().parent; D=P.parent/'data'
S=np.load(D/'indices.npz');f,a,b=(S[k] for k in ['fit','validation','test'])
assert np.array_equal(np.sort(np.r_[f,a,b]),np.arange(1797))
nf,na,nb=map(len,[f,a,b]); F=slice(nf);A=slice(nf,nf+na);B=slice(nf+na,None)
X=load_digits().data[np.r_[f,a,b]]/16
qset=['10','9','8','6','4','contrast9']
def center(z):return z-z[F].mean(axis=0)
def dist(z):return np.sqrt(np.mean(z*z))
def activation(t,p,d):return np.polynomial.polynomial.polyval(t,p.T,tensor=False)/(1+t*t)**d
def round32(v):return np.asarray(v,dtype=np.float32).astype(float)
def basis(t,d=3):
    z=(t-1j)/(t+1j)
    return np.stack([part for p in range(1,d+1) for part in ((z**p).real,(z**p).imag)],-1)
def transform(d):
    rows=[]
    for p in range(1,d+1):
        num=np.polynomial.polynomial.polypow([-1j,1],2*p)
        num=np.polynomial.polynomial.polymul(num,np.polynomial.polynomial.polypow([1,0,1],d-p))
        num-=np.polynomial.polynomial.polypow([1,0,1],d)
        assert num[2*d]==0
        rows.extend([num[:-1].real,num[:-1].imag])
    return np.array(rows)
T=transform(3);T4=transform(4)
def output(x,y):
    # All arrays centered on training images. Fit all output ranks from the same OLS prediction.
    v=np.linalg.lstsq(x[F],y[F],rcond=None)[0]
    q=np.linalg.svd(x[F]@v,full_matrices=False)[2]
    for key in qset:
        if key=='10': yield key,v,None
        elif key=='contrast9': yield key,(v-v.mean(axis=1,keepdims=True))[:,:9],np.c_[np.eye(9),-np.ones(9)]
        else:yield key,v@q[:int(key)].T,q[:int(key)]
def pivot(v,vs,R,key):
    # Among all index sets of output columns, select a maximum-volume minor.
    # The estimated contrast matrix has a fixed decoder, so no learned decoder is required.
    if key in ('10','contrast9'):return vs,v.shape[0]*(10 if key=='10' else 9),0
    q=int(key)
    idx=np.array(list(combinations(range(10),q)))
    j=idx[np.argmax(np.abs(np.linalg.det(R[:,idx].transpose(1,0,2))))]
    k=np.setdiff1d(np.arange(10),j)
    C=np.linalg.solve(R[:,j],R[:,k])
    assert np.max(abs(C))<1+1.e-10
    assert np.max(abs(v[:,j]@C-v[:,k]))<1.e-9
    p32=np.empty_like(v)
    p32[:,j]=round32(v[:,j])
    p32[:,k]=p32[:,j]@round32(C)
    return p32,len(v)*q+C.size,1
def joint(H,gram,rhs,c,v,y,old):
    # Centered regressors. Select a single regularization strength per model.
    n=len(v); R=np.repeat(v,c.shape[1],axis=0)
    cv=c.reshape(-1)
    K=gram*(R@R.T)
    z=(rhs*R).sum(axis=1)-K@cv
    best=(dist((old-y)[A]),c,'skip')
    for reg in [1e-6,1e-4,.01,1.]:
        dv=solve(K+reg*np.eye(len(z)),z,assume_a='pos',check_finite=False)
        test=dist((H[A]*dv)@R+old[A]-y[A])
        if test<best[0]:best=(test,c+dv.reshape(n,-1),str(reg))
    return best[1:]
def one(file):
    z=np.load(file)
    w,bias,p,v0,d0=[z[k].astype(float) for k in ['W','b','Q','V','d']]
    n=len(p); t0=(X@w+bias)/2;Y=activation(t0,p,4)@v0+d0; y=center(Y)
    yl=Y[B];ym=Y[F].mean(0)
    teacher=yl.argmax(1); m=np.sort(yl,axis=1);margin=m[:,-1]-m[:,-2]
    sv=np.linalg.svd(yl-yl.mean(0),compute_uv=False)
    scontrast=yl.mean(axis=1)
    U=np.linalg.svd(center(t0)[F],full_matrices=False)[2]
    base=64*n+n+8*n+10*n+10;rows=[]
    for r in [0,8,16,24]:
        if not r:t=ts=t0;wi=64*n
        else:
            u=U[:r];l=w/2@u.T; b1=t0[F].mean(0)-X[F].mean(0)@l@u
            t=X@l@u+b1;ts=X@round32(l)@round32(u)+round32(b1)
            wi=r*(64+n)
        h4=activation(t,p,4)
        H=center(basis(t));h=H.transpose(1,2,0)
        K0=h[:,:,F]@H[F].transpose(1,0,2)/nf
        a0=(h[:,:,F]@center(h4)[F].T[:,:,None])/nf
        C=np.linalg.solve(K0+1e-9*np.eye(6),a0)[:,:,0]
        h3=np.einsum('mnk,nk->mn',H,C)
        Z=H.reshape(len(X),-1);gram=Z[F].T@Z[F]/nf;rhs=Z[F].T@y[F]/nf
        opts=[]
        if r:opts.append(('frozen4','10',v0,None,None,'skip'))
        for key,L,R in output(center(h4),y):opts.append(('original4',key,L,R,None,'skip'))
        # Matched tuning control at unrestricted output rank. Change eight coefficients
        # per unit instead of six, holding the refitted output matrix fixed.
        v=next(o[2] for o in opts if o[:2]==('original4','10'))
        H4=center(basis(t,4)); Z4=H4.reshape(len(X),-1)
        g4=Z4[F].T@Z4[F]/nf; base4=center(h4)@v
        d4=Z4[F].T@(y-base4)[F]/nf
        J4,pen4=joint(Z4,g4,d4,np.zeros((n,8)),v,y,base4)
        opts.append(('joint4','10',v,None,J4,pen4))
        for key,L,R in output(h3,y):
            v=L if R is None else L@R
            opts.append(('scalar3',key,L,R,C,'skip'))
            J,pen=joint(Z,gram,rhs,C,v,y,h3@v)
            opts.append(('joint3',key,L,R,J,pen))
        for method,key,L,R,c,pen in opts:
            v=L if R is None else L@R
            vs=round32(L) if R is None else round32(L)@round32(R)
            degree=int(method[-1])
            pp=p if c is None else (p+c@T4 if degree==4 else c@T)
            hx=activation(t,pp,degree)
            if method=="joint4":
                assert abs(center(hx)-center(h4)-np.einsum("mnk,nk->mn",H4,c)).max()<1.e-8
            elif c is not None:
                assert abs(center(hx)-np.einsum('mnk,nk->mn',H,c)).max()<1.e-8
            dd=ym-hx[F].mean(0)@v if method!='frozen4' else d0
            if r and key=='10' and method in ('joint3','joint4'):
                path=P/'models'/(file.stem+'_r'+str(r)+'_'+method+'.npz')
                fp={name:value.astype(np.float32) for name,value in
                    dict(A=l,B=u,b=b1,V=v,Q=pp,d=dd).items()}
                np.savez(path,**fp)
            Yfit=hx@v+dd
            err=Yfit[B]-yl
            ys=activation(ts[B],round32(pp),degree)@vs+round32(dd)
            re=ys-yl
            vp,ncp,bytes_index=pivot(v,vs,R,key)
            yp=activation(ts[B],round32(pp),degree)@vp+round32(dd)
            pivot_slots=wi+n+pp.size+ncp+10
            assert np.isfinite(yp).all()
            centered=err-err.mean(1,keepdims=True)
            wout=L.size+(0 if R is None or key=='contrast9' else R.size)
            slots=wi+n+pp.size+wout+10
            floor=scontrast.std() if key=='contrast9' else np.linalg.norm(sv[int(key):])/np.sqrt(yl.size)
            assert dist(err)>=floor-1.e-9
            safe=margin>np.ptp(err,axis=1)
            flip=Yfit[B].argmax(1)!=teacher
            assert not np.any(safe&flip)
            if r==0 and method=='original4':
                if key=='10': assert dist(err)<1e-10
                if key=='contrast9': assert dist(centered)<1e-10
            rows.append(dict(model=file.stem,width=n,input_rank=r,output=key,method=method,
                penalty=pen,slots=slots,dense_slots=base,pivot_slots=pivot_slots,
                pivot_bytes=pivot_slots*4+bytes_index,pivot32_rmse=dist(yp-yl),
                pivot32_flips=(yp.argmax(1)!=teacher).sum(),pivot32_drift=dist(yp-Yfit[B]),train_rmse=dist((Yfit-Y)[F]),val_rmse=dist((Yfit-Y)[A]),
                rmse=dist(err),contrast_rmse=dist(centered),peak=np.max(abs(err)),
                flips=flip.sum(),unsafe=(~safe).sum(),above_010=(abs(err).max(1)>.1).sum(),
                floor=floor,stored32_rmse=dist(re),stored32_flips=(ys.argmax(1)!=teacher).sum(),
                stored32_drift=dist(ys-Yfit[B]),n_test=nb))
    return rows
def summarize(df):
    rows=[]
    for (r,k,kind),a in df.groupby(['input_rank','output','method']):
        N=a.n_test.sum()
        q=dict(input_rank=r,output=k,method=kind,models=len(a),slots=a.slots.sum(),
            pivot_slots=a.pivot_slots.sum(),pivot_bytes=a.pivot_bytes.sum(),
            pivot_saving_pct=100*(1-a.pivot_bytes.sum()/(a.dense_slots.sum()*4)),
            pivot32_flips=a.pivot32_flips.sum(),
            saving_pct=100*(1-a.slots.sum()/a.dense_slots.sum()),flips=a.flips.sum(),agree_pct=100*(1-a.flips.sum()/N),
            margin_safe_pct=100*(1-a.unsafe.sum()/N),above_010=a.above_010.sum(),peak=a.peak.max(),
            test_pairs=N,stored32_flips=a.stored32_flips.sum())
        for c in ['rmse','contrast_rmse','floor','stored32_rmse','stored32_drift','pivot32_rmse','pivot32_drift','train_rmse','val_rmse']:
            q[c]=dist(a[c].values)
        rows.append(q)
    return pd.DataFrame(rows)
if __name__=='__main__':
    assert __debug__
    (P/"models").mkdir(exist_ok=True)
    start=perf_counter();rows=[];files=sorted(D.glob('base_*.npz'));assert len(files)==20
    for file in files:
        rows.extend(one(file))
        print(file.name, round(perf_counter()-start,1),flush=True)
    df=pd.DataFrame(rows);df.to_csv(P/'panel.csv',index=False)
    table=summarize(df);table.to_csv(P/'summary.csv',index=False)
    print(table[['input_rank','output','method','saving_pct','rmse','contrast_rmse','floor','flips','stored32_flips']].to_string(index=False))
