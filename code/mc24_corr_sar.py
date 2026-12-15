"""x correlated with u in the SAR model and the SDM: u=g1 x + g2 (q*x) + U, q*x the average of x over the 3x3 block around each site (simulated at 9 points per site), x Levy-Brownian. Limits of Theorems 2 and 3.
usage: mc24_corr_sar.py [R]"""
import sys
from lib import *
from mc7_true_effects import qml,spec
R=int(sys.argv[1]) if len(sys.argv)>1 else 500; md=np.median
def conv(a,b):
    o={}
    for k,v in a.items():
        for l,z in b.items(): q=(k[0]+l[0],k[1]+l[1]); o[q]=o.get(q,0)+v*z
    return o
def add(a,b,s=1.): o=dict(a); [o.__setitem__(k,o.get(k,0)+s*v) for k,v in b.items()]; return o
gam=lambda a,b:-.5*np.array(list(a.values()))@np.linalg.norm(np.array(list(b),float)[None]-np.array(list(a),float)[:,None],axis=2)@np.array(list(b.values()))
one={(0,0):1.}; print("W|n|rho|b|theta|g1|g2|2SLS q25|q50|q75|limit q25|q50|q75|med|dif||SAR rho|SDM rho|SDM b|theta|b* limit|med |ATI-T| SDM|ADI SDM|c_loc")
for name in ("rook","queen"):
    w={k:1/len(stencil(name)) for k in stencil(name)}; Q9={(i,j):1/9 for i in (-1,0,1) for j in (-1,0,1)}; A1=add(w,one,-1.); A2=add(conv(w,w),one,-1.)
    for g1,g2 in ((.5,0.),(0.,.5)):
        fl=add({k:g2*v for k,v in Q9.items()},one,g1)                    # u = fl*x + U in local contrasts
        for r0,b0,t0 in ((0,0,0),(0,1,0),(.5,1,.5)):
            Qm=np.array([[gam(A1,A1),gam(A1,A2)],[gam(A1,A2),gam(A2,A2)]]); lev=lambda A,f:-sum(v*0 for v in A) if 0 else gam(A,add(f,{(0,0):-sum(f.values())} ,1.))
            # sum_i (A x)_i u_i /(n a): -1/2 sum_k A_k g_xu(k); g_xu from polarization of x with f*x, f symmetric
            def gxu(k,f): s=0.; nk=np.linalg.norm; kv=np.array(k,float); return sum(v*(.5*nk(kv-l)+.5*nk(kv+l)-nk(np.array(l,float))) for l,v in f.items())
            alu=np.array([.5*sum(v*gxu(k,fl) for k,v in A.items()) for A in (A1,A2)]); al=np.array([.5*sum(v*np.hypot(*k) for k,v in A.items()) for A in (A1,A2)])
            pw=dict(one); r=np.zeros(2); rx=np.zeros(2); bs=0.; T=1 if r0==0 else 14
            for t in range(T):
                nx=conv(pw,w); C=add(nx,one,-1.); r+=r0**t*np.array([gam(A1,C),gam(A2,C)])*b0; rx+=r0**t*np.array([gam(A1,conv(C,fl)),gam(A2,conv(C,fl))]); D=conv(pw,A1); bs+=r0**t*(gam(A1,conv(D,add({k:t0*v for k,v in w.items()},one,b0)))+gam(A1,conv(D,fl))); pw={k:v for k,v in nx.items() if abs(v)>1e-9}
            bs/=gam(A1,A1); cl=sum(v*gxu(k,fl) for k,v in w.items())/sum(v*np.hypot(*k) for k,v in w.items())
            for m in (16,32,64):
                rng=np.random.default_rng([24,m]); S,_=grid(m,2); n=len(S); W=W_lattice(m,2,name); lam=spec(W); g=(np.arange(-1,m+1)+.5)/m; E=np.array([(a,b) for a in g for b in g]); M=m+2; LE=cholesky(lbm_cov(E+1)+1e-12*np.eye(len(E)),lower=True); XE=LE@rng.normal(size=(M*M,R)); del LE; Z=XE.reshape(M,M,R); x=Z[1:-1,1:-1].reshape(n,R); xb=sum(Z[1+i:M-1+i,1+j:M-1+j] for i in (-1,0,1) for j in (-1,0,1)).reshape(n,R)/9; L=cholesky(lbm_cov(S)+1e-12*np.eye(n),lower=True); u=g1*x+g2*xb+L@rng.normal(size=(n,R)); Wx=W@x; y=np.linalg.solve(np.eye(n)-r0*W,b0*x+t0*Wx+u); Wy=W@y; c_=lambda a:a-a.mean(0); cu=(c_(x)*u).sum(0)/(c_(x)**2).sum(0); T_=(b0+t0+cu)/(1-r0)
                if t0==0:
                    ze=cu[:,None]*al-alu; ps=ze/(1-r0)+r+rx; Qi=np.linalg.inv(Qm); lim=r0+np.einsum('ra,ab,rb->r',ps,Qi,ze)/np.einsum('ra,ab,rb->r',ps,Qi,ps); b2,_=tsls_batch(y,Wy,[x],[Wx,W@Wx]); o=[*np.percentile(b2[:,0],[25,50,75]),*np.percentile(lim,[25,50,75]),md(abs(b2[:,0]-lim))]
                else: o=[np.nan]*7
                r1,_=qml(y,Wy,[x],lam); r2,bd=qml(y,Wy,[x,Wx],lam); e0=(1/(1-r2[:,None]*lam)).mean(1); e1=(lam/(1-r2[:,None]*lam)).mean(1); o+=[md(r1),md(r2),md(bd[0]),md(bd[1]),bs,md(abs(bd.sum(0)/(1-r2)-T_)),md(bd[0]*e0+bd[1]*e1),cl]; print(f"{name}|{n}|{r0}|{b0}|{t0}|{g1}|{g2}|"+"|".join(f"{v:.3f}" for v in o),flush=True)
