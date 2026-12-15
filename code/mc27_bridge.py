"""kappa hat for x=Levy-Brownian+noise of standard deviation s, and three approximations: kappa_g (noise of order a_n), Proposition 1(b) (fixed noise) and kappa-bar_n of Proposition 1 at the sample moments of X."""
from lib import *
R=500; rng=np.random.default_rng(2727); c=lambda a:a-a.mean(0); md=np.median
print("n|s|S median|kappa hat|own weight|slope theta|slope b|kappa_g|own|Prop1a kappa|own|kappa-bar|own|median |khat-kbar|")
for m in(32,64):
    S,_=grid(m,2); n=m*m; W=W_lattice(m,2,"rook"); L=cholesky(lbm_cov(S+.5),lower=True); h=1/m; mu=1.; om=1-.5*1.2071068; w2=.25
    for s in(.02,.05,.1,.2,.4):
        X=L@rng.normal(size=(n,R)); u=L@rng.normal(size=(n,R)); x=X+s*rng.normal(size=(n,R)); V=(c(X)**2).mean(0); xc=c(x); d=c(W@x-x); a,b,e=(xc*xc).sum(0),(xc*d).sum(0),(d*d).sum(0); k=-b/(e-b*b/a); sr=b/a; own=1-k*(1+sr); cu=(xc*u).sum(0)/a
        B,_=ols_batch(u,[x,W@x]); sl=lambda v:(v@cu)/(cu@cu); nu=s*s/h; kg=(.5*mu+nu)/(om+nu*(1+w2)); re=s*s/(V+s*s); k1=1/(1+w2-re); q=.5*h*mu+s*s; r=q/(V+s*s); kb=q/(h*om+s*s*(1+w2)-r*q)
        print(f"{n}|{s}|{md(sr):.2f}|{md(k):.2f}|{md(own):.2f}|{sl(B[1]):.2f}|{sl(B[0]):.2f}|{kg:.2f}|{1-kg:.2f}|{md(k1):.2f}|{md(w2*k1):.2f}|{md(kb):.2f}|{md(1-kb*(1-r)):.2f}|{md(abs(k-kb)):.2f}",flush=True)
