"""Per-sample refinement version of mc20_fqml.py (fqml_ps). Feasible QML with local refinement of the variogram grid (fqml.py); designs of mc17_glsqml.py feas. usage: mc20b_fqml_ps.py m R [laws]"""
import sys
from fqml_ps import *
from mc7_true_effects import spec
from mc8_fields import fbm
m,R=int(sys.argv[1]),int(sys.argv[2]); LW=sys.argv[3].split(",") if len(sys.argv)>3 else ["LBM","noise","H75"]; md=np.median; iq=lambda v:np.subtract(*np.percentile(v,[75,25]))/1.349
S,_=grid(m,2); n=m*m; W=W_lattice(m,2,"rook"); lam=np.sort(spec(W)); ch=lambda K:cholesky(K+1e-11*np.eye(n),lower=True); L=ch(lbm_cov(S)); L75=ch(fbm(S,.75)); J={}
for law in LW:
    rng=np.random.default_rng([2020,m,len(law)]); dr=lambda:L75@rng.normal(size=(n,R)) if law=="H75" else L@rng.normal(size=(n,R))+(.1*rng.normal(size=(n,R)) if law=="noise" else 0); x,u=dr(),dr()
    for d in ((0.,1.,0.),(0.,1.,.5),(.5,1.,0.)):
        y=np.linalg.solve(np.eye(n)-d[0]*W,d[1]*x+d[2]*W@x+u)
        for nm,X in (("SAR",[x]),("SDM",[x,W@x])):
            if not(nm=="SAR" and d[2]): J[law,d,nm]=dict(Z=[y,W@y]+X,r0=d[0])
fqml(S,J,lam,(0.,),log=True); print("n|law|rho|b|theta|model|rho med|disp|b med|disp|theta med|disp|LR rej true rho|LR rej rho=0|median H|LR rej true rho, grid without refinement in H")
for (law,d,nm),j in J.items(): b=j["b"]; c=lambda i,g:g(b[:,i]) if i<b.shape[1] else np.nan; print(f"{n}|{law}|{d[0]}|{d[1]}|{d[2]}|{nm}|"+"|".join(f"{z:.3f}" for z in (md(j["r"]),iq(j["r"]),c(0,md),c(0,iq),c(1,md),c(1,iq),np.mean(lr(j,d[0])>3.841),np.mean(lr(j,0.)>3.841),md(j["par"][:,2]),np.mean(lr(j,d[0],"coarse")>3.841))),flush=True)
