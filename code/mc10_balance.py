"""Balance condition of Proposition A.2: root mean square of (nh)^{-1} sum w_ij (x_j-x_i)(z_j+z_i), z=x,u; demeaned; 6-NN; and one-sided lattice weights."""
import numpy as np
from lib import *
rng=np.random.default_rng(1010); R=1000
for m in (16,32,64):
    n=m*m
    for lab in ("6nn uniform","6nn clustered","rook","upstream"):
        S=grid(m,2)[0] if lab in("rook","upstream") else (rng.uniform(size=(n,2)) if "uni" in lab else rng.beta(2,4,size=(n,2)))
        if lab=="rook": W=W_lattice(m,2,"rook")
        elif lab=="upstream":
            J=grid(m,2)[1]; W=np.zeros((n,n)); a=J[:,0]>0; W[np.where(a)[0],(J[a]-[1,0])@[m,1]]=1; W[~a,np.where(~a)[0]+m]=1
        else: W=W_knn(S,6)
        L=cholesky(lbm_cov(S)+1e-11*np.eye(n),lower=True); X,U=[(lambda a:a-a.mean(0))(L@rng.normal(size=(n,R))) for _ in (0,1)]; WX=W@X; D=WX-X
        f=lambda Z:((X*0+1)*((W@(X*Z))-X*Z+WX*Z-X*(W@Z))).sum(0)/m  # sum_j w_ij (x_j-x_i)(z_j+z_i)
        d=D-D.mean(0); a=(X*d).sum(0); k=-a/((d*d).sum(0)-a*a/(X*X).sum(0))
        print(f"{lab}|{n}|rms x {np.sqrt((f(X)**2).mean()):.3f}|rms u {np.sqrt((f(U)**2).mean()):.3f}|khat q10/50/90 {np.percentile(k,[10,50,90]).round(3)}",flush=True)
