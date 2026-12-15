import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from lib import *
plt.rcParams.update({"font.size":10,"font.family":"serif","axes.spines.top":False,"axes.spines.right":False})
rng=np.random.default_rng(6); R=600; fig,ax=plt.subplots(1,2,figsize=(6.3,2.9),sharey=True)
for a,(d,name,m,t) in zip(ax,((1,"nn1",4096,r"(a) $d=1$, two neighbors, $\kappa_W=1$"),(2,"rook",64,r"(b) $d=2$, rook, $\kappa_W=1.26$"))):
    S,_=grid(m,d); n=m**d; W=W_lattice(m,d,name); L=cholesky(lbm_cov(S)+1e-12*np.eye(n),lower=True)
    Y=L@rng.normal(size=(n,R)); X=L@rng.normal(size=(n,R)); c=ols_batch(Y,[X])[0][0]; B,_=ols_batch(Y,[X,W@X]); k=kappa(name)
    g=np.array([-1.6,1.6]); a.plot(c,B[1],'.',ms=3,color="#1f5fa8",label=r"$\hat\theta$ (neighbor)"); a.plot(c,B[0],'.',ms=3,color="#c4501b",label=r"$\hat b$ (own)")
    a.plot(g,k*g,'k-',lw=.8); a.plot(g,(1-k)*g,'k--',lw=.8); a.set_xlim(-1.6,1.6); a.set_ylim(-2.1,2.1); a.set_title(t,fontsize=10); a.set_xlabel(r"slope of $u$ on $x$, $\hat c_u$")
ax[0].set_ylabel("SLX coefficients minus true values"); ax[0].legend(frameon=False,fontsize=9,markerscale=3); fig.tight_layout(); fig.savefig("../tables/fig1.pdf")
fig.savefig("../tables/fig1.png",dpi=130)
