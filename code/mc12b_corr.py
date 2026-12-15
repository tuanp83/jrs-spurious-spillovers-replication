"""Median sample correlation of x and Wx, and of x over pairs of neighbors, for the designs of mc12_range.py. R=400."""
from mc7_true_effects import *
R=400; rng=np.random.default_rng(1213); print("c|n|corr(x,Wx) q10|q50|q90|pairwise q50")
for m in (16,32,64):
    S,_=grid(m,2); n=m*m; W=W_lattice(m,2,"rook"); A=(W>0)*1.; D=dist(S); np.fill_diagonal(D,0)
    for c in (1,5,20,100):
        x=cholesky(np.exp(-c*D)/(2*c)+1e-12*np.eye(n),lower=True)@rng.normal(size=(n,R)); x-=x.mean(0); v=W@x; v-=v.mean(0); r=(x*v).sum(0)/np.sqrt((x*x).sum(0)*(v*v).sum(0)); p=(x*(A@x)).sum(0)/A.sum()/((x*x).mean(0))
        print(f"{c}|{n}|"+"|".join(f"{z:.3f}" for z in (*np.percentile(r,[10,50,90]),np.median(p))),flush=True)
