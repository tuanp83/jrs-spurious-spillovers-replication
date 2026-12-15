"""Increasing domain: exponential covariance exp(-c|s-r|)/(2c) with c h fixed, so that the correlation between neighbors is fixed while the region grows. Rook weights, d=2."""
from mc7_true_effects import *
rng=np.random.default_rng(1919); md=np.median; R=1000; kW=1.2612; om=1-.5*(0.25*0+.25*2+.5*2**.5); print("c h|n|c|corr(x,Wx)|median khat|median khat_Omega|slope theta|sd of c*chat (limit 1.253)|sd of (ch)^.5 t (limit %.3f)|rej theta|limit formula rej|SAR rho|SDM rho"%(kW*(np.pi*om)**.5))
from scipy.stats import norm
for ch in (.0625,.125,.25,.5,1.):
    for m in (16,32,64):
        S,_=grid(m,2); n=m*m; W=W_lattice(m,2,"rook"); lam=np.sort(spec(W)); c=ch*m; D=dist(S); np.fill_diagonal(D,0); C=np.exp(-c*D)/(2*c); L=cholesky(C+1e-12*np.eye(n),lower=True); x,u=L@rng.normal(size=(n,R)),L@rng.normal(size=(n,R)); Wx=W@x; X=x-x.mean(0); d=Wx-x; d=d-d.mean(0); sx=(X*X).sum(0); a=(X*d).sum(0); Sp=(d*d).sum(0)-a*a/sx; kh=-a/Sp; CX=C@X; kO=kh+sx/Sp*(d*CX).sum(0)/(X*CX).sum(0); cu=(X*u).sum(0)/sx; B,t=ols_batch(u,[x,Wx]); rs,_=qml(u,W@u,[x],lam); rd,_=qml(u,W@u,[x,Wx],lam)
        print(f"{ch}|{n}|{c:.1f}|{md([np.corrcoef(x[:,j],Wx[:,j])[0,1] for j in range(R)]):.3f}|{md(kh):.3f}|{md(kO):.3f}|{(B[1]@cu)/(cu@cu):.3f}|{c*cu.std():.3f}|{ch**.5*t[1].std():.3f}|{np.mean(abs(t[1])>1.96):.3f}|{2*norm.sf(1.96*ch**.5/(kW*(np.pi*om)**.5)):.3f}|{md(rs):.3f}|{md(rd):.3f}",flush=True)
