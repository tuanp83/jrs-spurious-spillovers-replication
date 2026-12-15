"""SLX regression when x and u are correlated through a common component F (Proposition on confounded regressors). d=2, rook, b=theta=0, R=1000.
rough: x=L1+F, u=L2+F, F Levy-Brownian (delta=1/2); prop: x=L1, u=L2+L1 (delta=1)."""
from lib import *
from mc9_size_fn import gls
from scipy import stats
rng=np.random.default_rng(1515); R=1000; md=np.median
print("design|n|delta|delta in sample scale|mean c|mean theta|mean b|mean khat(c-delta)|mean delta+own|slope of theta on c-delta|share theta>0|share b<0|rej theta OLS|rej theta GLS|rej b GLS")
for m in (16,32,64):
    S,_=grid(m,2); n=m*m; W=W_lattice(m,2,"rook"); D=dist(S); np.fill_diagonal(D,0); r=np.sqrt((S**2).sum(1)); L=cholesky(lbm_cov(S)+1e-12*np.eye(n),lower=True); Li=solve_triangular(L,np.eye(n),lower=True)
    a,e,f,g=[L@rng.normal(size=(n,R)) for _ in range(4)]; rng.normal(size=(n,R))
    for nm,x,u,de,dn in (("rough",a+f,e+f,.5,.5),("prop",a,e+a,1.,1.)):
        Wx=W@x; X=x-x.mean(0); d=Wx-x; d=d-d.mean(0); sx=(X*X).sum(0); q=(X*d).sum(0); p=(d*d).sum(0); kh=-q/(p-q*q/sx); s=q/sx; c=(X*u).sum(0)/sx; B,t=ols_batch(u,[x,Wx]); tg,_=gls(u,[x,Wx],Li); cr=stats.t.ppf(.975,n-3); z=c-de
        o=[de,dn,c.mean(),B[1].mean(),B[0].mean(),(kh*z).mean(),(de+(1-kh*(1+s))*z).mean(),((B[1]-B[1].mean())*(z-z.mean())).sum()/((z-z.mean())**2).sum(),np.mean(B[1]>0),np.mean(B[0]<0),np.mean(abs(t[1])>1.96),np.mean(abs(tg[1])>cr),np.mean(abs(tg[0])>cr)]
        print(f"{nm}|{n}|"+"|".join(f"{v:.3f}" for v in o),flush=True)
