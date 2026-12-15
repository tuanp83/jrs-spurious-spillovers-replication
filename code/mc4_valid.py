"""Size and power at nominal 5%: H0 theta=0 in SLX (OLS, Conley-Bartlett HAC, differenced OLS with LBM variance, LBM-GLS);
SAR: 2SLS t for rho, LBM-GLS Anderson-Rubin F test of rho=rho0. Regular rook lattice and uniform random sites with 6-NN W."""
import numpy as np
from scipy import stats
from lib import *
rng=np.random.default_rng(4); R=2000
def gls(Y,Xs,Li,k):
    """returns coef,t for batch; whitening Li"""
    n,RR=Y.shape; one=(Li@np.ones(n)); y=Li@Y; Z=[Li@x for x in Xs]
    p=lambda V:V-np.outer(one,one@V)/(one@one); y=p(y); Z=np.stack([p(z) for z in Z])
    A=np.einsum('anr,bnr->rab',Z,Z); c=np.einsum('anr,nr->ra',Z,y); Ai=np.linalg.inv(A); B=np.einsum('rab,rb->ra',Ai,c)
    e=y-np.einsum('anr,ra->nr',Z,B); rss=(e**2).sum(0); s2=rss/(n-len(Xs)-1)
    return B.T,(B/np.sqrt(s2[:,None]*np.einsum('raa->ra',Ai))).T,rss
def conley_t(Y,Xs,K):
    B,_=ols_batch(Y,Xs); Z=np.stack([x-x.mean(0) for x in Xs]); y=Y-Y.mean(0); e=y-np.einsum('anr,ar->nr',Z,B)
    Ai=np.linalg.inv(np.einsum('anr,bnr->rab',Z,Z)); U=Z*e; KU=np.stack([K@u for u in U]); Om=np.einsum('anr,bnr->rab',U,KU)
    V=Ai@Om@Ai; return B/np.sqrt(np.einsum('raa->ra',V)).T
def AR(Y,WY,X,WX,W2X,r0,Li,n):
    y=Y-r0*WY; _,_,r1=gls(y,[X,WX,W2X],Li,0); _,_,r2=gls(y,[X],Li,0)
    return ((r2-r1)/2)/(r1/(n-4))>stats.f.ppf(.95,2,n-4)
for site in ("rook","random6nn"):
    for m in (16,32):
        n=m*m; S=grid(m,2)[0] if site=="rook" else rng.uniform(size=(n,2)); W=W_lattice(m,2,"rook") if site=="rook" else W_knn(S,6)
        Ds=dist(S); np.fill_diagonal(Ds,0); L=cholesky(lbm_cov(S)+1e-12*np.eye(n),lower=True); Li=solve_triangular(L,np.eye(n),lower=True)
        K=np.prod(np.maximum(1-abs(S[:,None,:]-S[None,:,:])/.2,0),axis=2)  # Conley (1999), eq. (3.14): product Bartlett window, PSD
        crit=stats.t.ppf(.975,n-3)
        E=lambda c:cholesky(np.exp(-c*Ds)/(2*c)+1e-12*np.eye(n),lower=True)
        for err in ("LBM","LTU c=5","LTU c=20","LBM+noise .05"):
            Lu={"LBM":L,"LBM+noise .05":L}.get(err); Lu=E(float(err.split('=')[1])) if Lu is None else Lu
            U=Lu@rng.normal(size=(n,R)); X=Lu@rng.normal(size=(n,R))
            if "noise" in err: U=U+.05*rng.normal(size=(n,R))
            WX=W@X; W2X=W@WX; out=[]
            for th in (0,.25):
                Y=th*WX+U; WY=W@Y; tO=ols_batch(Y,[X,WX])[1][1]; tC=conley_t(Y,[X,WX],K)[1]; G=gls(Y,[X,WX],Li,0)
                out.append((np.mean(abs(tO)>crit),np.mean(abs(tC)>1.96),np.mean(abs(G[1][1])>crit),np.percentile(G[0][1],[10,50,90]).round(3)))
            Y=U; WY=W@Y; b,V=tsls_batch(Y,WY,[X],[WX,W2X]); rr=np.mean(abs(b[:,0]/np.sqrt(V[:,0,0]))>1.96)
            ar0=AR(Y,WY,X,WX,W2X,0.,Li,n).mean()
            # SAR truth rho=.5 beta=1
            Y=np.linalg.solve(np.eye(n)-.5*W,X+U); WY=W@Y; ar5=AR(Y,WY,X,WX,W2X,.5,Li,n).mean(); arp=AR(Y,WY,X,WX,W2X,0.,Li,n).mean()
            print(f"{site} n={n} {err:14s} theta=0: OLS {out[0][0]:.3f} Conley {out[0][1]:.3f} GLS {out[0][2]:.3f} | theta=.25: OLS {out[1][0]:.3f} Conley {out[1][1]:.3f} GLS {out[1][2]:.3f} GLSq {out[1][3]} | SAR null: 2SLS-t {rr:.3f} AR(0) {ar0:.3f} | rho=.5: AR(.5) {ar5:.3f} AR(0) {arp:.3f}",flush=True)
