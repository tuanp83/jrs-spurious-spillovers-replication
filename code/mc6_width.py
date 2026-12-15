"""QML and 2SLS total effects against the Green-function criterion G_W vs kappa_W-1.
g_n = n^{-1} sum_{eigenvalues<1} lam/(1-(1-h)lam)."""
import numpy as np, itertools, lib
from lib import *
from scipy.integrate import quad
rng=np.random.default_rng(7); R=1000
ext={"rad2":[p for p in itertools.product(range(-2,3),repeat=2) if 0<p[0]**2+p[1]**2<=4],"rad3":[p for p in itertools.product(range(-3,4),repeat=2) if 0<p[0]**2+p[1]**2<=9],"cube":[p for p in itertools.product((-1,0,1),repeat=3) if any(p)]}
old=lib.stencil; lib.stencil=lambda n:ext[n] if n in ext else old(n)
def green3(name,N=240):
    P=np.array(lib.stencil(name)); def_=None
    out=[]
    for M in (N//2,N):
        g=(np.arange(M)+.5)/M*2*np.pi; w=0
        c=[np.cos(np.outer(np.arange(-1,2),g)),np.sin(np.outer(np.arange(-1,2),g))]
        a=np.cos(g)
        A,B,C=np.meshgrid(a,a,a,indexing='ij',sparse=True)
        wh=(A+B+C)/3 if name=="six" else ((1+2*A)*(1+2*B)*(1+2*C)-1)/26
        out.append(np.mean(1/(1-wh))-1)
    return 2*out[1]-out[0]
for d,name,ms in ((2,"rook",(16,32,64)),(2,"queen",(16,32,64)),(2,"rad2",(16,32,64)),(2,"rad3",(16,32,64)),(3,"six",(8,12,16)),(3,"cube",(8,12,16))):
    G=green3(name) if d==3 else np.inf
    for m in ms:
        S,_=grid(m,d); n=m**d; W=W_lattice(m,d,name); L=cholesky(lbm_cov(S)+1e-12*np.eye(n),lower=True)
        Y=L@rng.normal(size=(n,R)); X=L@rng.normal(size=(n,R)); WX=W@X; WY=W@Y
        c=ols_batch(Y,[X])[0][0]; b2,_=tsls_batch(Y,WY,[X],[WX,W@WX]); a2=b2[:,1]/(1-b2[:,0])
        sq=np.sqrt(W.astype(bool).sum(1)); Ws=W*sq[:,None]/sq[None]; ev=np.linalg.eigvalsh((Ws+Ws.T)/2); Xd=X-X.mean(0)
        pr=lambda V:(V-V.mean(0))-Xd*((Xd*(V-V.mean(0))).sum(0)/(Xd**2).sum(0))
        ey,ew=pr(Y),pr(WY); a0,a1,aa=(ey**2).sum(0),(ey*ew).sum(0),(ew**2).sum(0)
        dl=np.concatenate([np.exp(np.linspace(np.log(1e-7),np.log(.05),4000)),np.linspace(.05,1.95,1500)[1:]]); rg=1-dl
        ld=np.array([np.log(np.abs(1-r*ev)).mean() for r in rg]); ll=ld[:,None]-.5*np.log(a0-2*rg[:,None]*a1+rg[:,None]**2*aa); j=ll.argmax(0); dq=dl[j]
        bq=(Xd*(Y-(1-dq)*WY)).sum(0)/(Xd**2).sum(0); aq=bq/dq; adi=np.array([bq[k]*np.mean(1/(1-(1-dq[k])*ev)) for k in range(R)])
        e=ev[ev<1-1e-10]; g=(e/(1-(1-1/m)*e)).sum()/n
        print(f"{name} n={n} kappa-1={lib.kappa(name)-1:.3f} G={G:.3f} gn={g:.3f} QML1-rho={np.median(dq):.4f} QMLbeta={np.median(abs(bq)):.4f} QMLati={np.median(abs(aq-c)):.3f} QMLadi={np.median(abs(adi)):.3f} TSLSati={np.median(abs(a2-c)):.3f} c={np.median(abs(c)):.3f}",flush=True)
