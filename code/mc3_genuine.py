"""Genuine relation y=x+.5Wx+v, v iid N(0,.2^2): se of total vs split; sd over replications."""
import numpy as np
from lib import *
rng=np.random.default_rng(3); R=2000; sv=.2
for d,name,ms,om in ((1,"nn1",(200,800,3200),.5),(2,"rook",(16,32,64),.3964),(3,"six",(8,12,16),.3619)):
    for m in ms:
        S,_=grid(m,d); n=m**d; W=W_lattice(m,d,name); L=cholesky(lbm_cov(S)+1e-12*np.eye(n),lower=True)
        X=L@rng.normal(size=(n,R)); WX=W@X; Y=X+.5*WX+sv*rng.normal(size=(n,R)); B,t=ols_batch(Y,[X,WX])
        iq=lambda v:np.subtract(*np.percentile(v,[75,25]))/1.349
        print(f"{name} n={n}: sd theta={iq(B[1]):.4f} theory={sv/np.sqrt(n/m*om):.4f} | sd total={iq(B.sum(0)):.4f} sqrt(n)*sd={np.sqrt(n)*iq(B.sum(0)):.3f}",flush=True)
