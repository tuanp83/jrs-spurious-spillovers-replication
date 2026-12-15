"""General local variogram g: kappa = m_g/(2 m_g - D_g). Fractional fields g(k)=|k|^{2H}; LBM + small noise g(k)=|k|+2 nu 1(k!=0); d=1 AR(1) partial sums."""
import numpy as np
from lib import *
rng=np.random.default_rng(5); R=2000; slope=lambda a,c:(a@c)/(c@c)
def kg(name,g):
    P=np.array(stencil(name),float); N=lambda U:np.linalg.norm(U,axis=-1); m=g(N(P)).mean(); D=g(N(P[:,None]-P[None])).mean(); return m/(2*m-D)
def run(lab,name,m,d,L,k,extra=None):
    n=m**d; W=W_lattice(m,d,name); Y=L@rng.normal(size=(n,R)); X=L@rng.normal(size=(n,R))
    if extra: X=X+extra*rng.normal(size=(n,R)); Y=Y+extra*rng.normal(size=(n,R))
    WX=W@X; c=ols_batch(Y,[X])[0][0]; B,t=ols_batch(Y,[X,WX]); Xd=X-X.mean(0); Dx=WX-X
    print(f"{lab:26s} {name} n={n} kappa={k:.3f} ratio={np.median(-(Xd*Dx).sum(0)/(((Dx-Dx.mean(0))**2).sum(0)-(Xd*Dx).sum(0)**2/(Xd**2).sum(0))):.3f} slope theta={slope(B[1],c):.3f} b={slope(B[0],c):.3f} rej b={np.mean(abs(t[0])>1.96):.3f} theta={np.mean(abs(t[1])>1.96):.3f}",flush=True)
for d,name,m in ((1,"nn1",200),(1,"nn1",3200),(2,"rook",16),(2,"rook",64)):
    S,_=grid(m,d); n=m**d; D=dist(S); np.fill_diagonal(D,0); r=np.sqrt((S**2).sum(1)); h=1/m
    for H in (.25,.75):
        C=.5*(r[:,None]**(2*H)+r[None]**(2*H)-D**(2*H)); run(f"fractional H={H}",name,m,d,cholesky(C+1e-12*np.eye(n),lower=True),kg(name,lambda q:q**(2*H)))
    nu=.5; run("LBM+noise var .5h",name,m,d,cholesky(lbm_cov(S)+1e-12*np.eye(n),lower=True),kg(name,lambda q:q+2*nu*(q>0)),np.sqrt(nu*h))
for n in (200,3200):
  for ph in (-.5,.5):
    E=ph**abs(np.subtract.outer(np.arange(n),np.arange(n)))/(1-ph**2); L=np.cumsum(cholesky(E,lower=True),0)/np.sqrt(n)
    s=1/(1-ph**2); g=lambda q:s*np.where(q>0,np.where(q==1,1,2+2*ph),0); run(f"partial sums AR(1) {ph}","nn1",n,1,L,kg("nn1",g))
