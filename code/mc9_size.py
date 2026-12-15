"""Size at 5% of OLS t, LBM-GLS t (theta=0, SLX), 2SLS t and GLS Anderson-Rubin (rho=0, SAR); error laws beyond LBM, x has the law of u."""
import numpy as np
from scipy import stats
from lib import *
from mc8_fields import fbm
rng=np.random.default_rng(909); R=2000
def gls(Y,Xs,Li):
    n=len(Y); o=Li@np.ones(n); p=lambda V:V-np.outer(o,o@V)/(o@o); y=p(Li@Y); Z=np.stack([p(Li@x) for x in Xs]); A=np.einsum('anr,bnr->rab',Z,Z); c=np.einsum('anr,nr->ra',Z,y); Ai=np.linalg.inv(A); B=np.einsum('rab,rb->ra',Ai,c); e=y-np.einsum('anr,ra->nr',Z,B); rss=(e**2).sum(0); return (B/np.sqrt(rss[:,None]/(n-len(Xs)-1)*np.einsum('raa->ra',Ai))).T,rss
print("site|n|law|OLS t|GLS t|2SLS t|GLS AR")
for site in ("rook","6nn"):
    for m in (16,32,48):
        n=m*m; S=grid(m,2)[0] if site=="rook" else rng.uniform(size=(n,2)); W=W_lattice(m,2,"rook") if site=="rook" else W_knn(S,6); ch=lambda K:cholesky(K+1e-11*np.eye(n),lower=True); L=ch(lbm_cov(S)); Li=solve_triangular(L,np.eye(n),lower=True); D=dist(S); np.fill_diagonal(D,0)
        off=np.array([(a,b) for a in (-1,0,1) for b in (-1,0,1)])/m; P=(S[:,None]+off[None]).reshape(-1,2)+2; Av=sum(L2@L2.T for L2 in ()) if False else None
        r=np.sqrt((P**2).sum(1)).reshape(n,9).mean(1); K9=np.zeros((n,n))
        for i in range(9):
            for j in range(9): K9+=np.sqrt(((S[:,None]+off[i]-S[None]-off[j])**2).sum(-1))/81
        laws={"LBM":L,"LTU":ch(np.exp(-20*D)/40),"noise":None,"avg":ch(.5*(r[:,None]+r[None]-K9)),"H75":ch(fbm(S,.75)),"aniso":ch(lbm_cov(S@np.diag([3.,1.])))}
        for nm,F in laws.items():
            dr=lambda:(L@rng.normal(size=(n,R))+.1*rng.normal(size=(n,R))) if F is None else F@rng.normal(size=(n,R))
            u,x=dr(),dr(); Wx=W@x; W2=W@Wx; t=ols_batch(u,[x,Wx])[1][1]; cr=stats.t.ppf(.975,n-3); tg,_=gls(u,[x,Wx],Li); b,V=tsls_batch(u,W@u,[x],[Wx,W2]); _,r1=gls(u,[x,Wx,W2],Li); _,r2=gls(u,[x],Li); F_=(r2-r1)/2/(r1/(n-4))
            print(f"{site}|{n}|{nm}|{np.mean(abs(t)>cr):.3f}|{np.mean(abs(tg[1])>cr):.3f}|{np.mean(abs(b[:,0]/np.sqrt(V[:,0,0]))>1.96):.3f}|{np.mean(F_>stats.f.ppf(.95,2,n-4)):.3f}",flush=True)
