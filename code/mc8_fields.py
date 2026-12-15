"""Allocation ratio when x is LBM, LBM plus noise, locally averaged, fractional; rook lattice and 6-NN on irregular sites.
b=1, theta=0, u LBM. kap_hat=-Sxd/(Sdd-Sxd^2/Sxx); theory kappa_g or kappa_n."""
import numpy as np
from lib import *
rng=np.random.default_rng(808); R=1000; md=np.median
def fbm(S,H): r=np.sqrt((S**2).sum(1));D=dist(S);np.fill_diagonal(D,0);return .5*(r[:,None]**(2*H)+r[None]**(2*H)-D**(2*H))
def avg3(m):
    _,J=grid(m,2); n=m*m; W=np.zeros((n,n))
    for a in (-1,0,1):
        for b in (-1,0,1):
            T=J+np.array((a,b)); ok=((T>=0)&(T<m)).all(1); W[np.where(ok)[0],T[ok]@np.array([m,1])]=1
    return W/W.sum(1,keepdims=True)
def stat(x,u,W,lab,th):
    y=x+u; Wx=W@x; X=x-x.mean(0); d=Wx-x; d=d-d.mean(0); B,_=ols_batch(y,[x,Wx]); cu=(X*u).sum(0)/(X**2).sum(0); sl=lambda a:(a@cu)/(cu@cu); a=(X*d).sum(0); k=-a/((d*d).sum(0)-a*a/(X*X).sum(0))
    print(f"{lab}|{len(x)}|{th:.3f}|{md(k):.3f}|{sl(B[0]-1):.3f}|{sl(B[1]):.3f}|{np.mean((B[0]-1)*B[1]<0):.3f}",flush=True)
if __name__=="__main__":
    print("design|n|kappa theory|kappa-hat|slope bhat-b|slope thetahat|share opposite signs")
    g=lambda f:(lambda P:(lambda mu,De:mu/(2*mu-De))(np.mean([f(np.linalg.norm(p)) for p in P]),np.mean([f(np.linalg.norm(p-q)) for p in P for q in P])))(np.array(stencil("rook"),float))
    # variogram of 3x3 averaged LBM
    O=np.array([(a,b) for a in (-1,0,1) for b in (-1,0,1)],float); ga=lambda r:np.mean([np.linalg.norm(r+o-p) for o in O for p in O])-np.mean([np.linalg.norm(o-p) for o in O for p in O])
    P=np.array(stencil("rook"),float); mu=np.mean([ga(p) for p in P]); De=np.mean([ga(p-q) for p in P for q in P]); kav=mu/(2*mu-De)
    for m in (16,32,64):
        n=m*m; S,_=grid(m,2); W=W_lattice(m,2,"rook"); ch=lambda K:cholesky(K+1e-11*np.eye(n),lower=True); L=ch(lbm_cov(S)); x=L@rng.normal(size=(n,R)); u=L@rng.normal(size=(n,R)); e=rng.normal(size=(n,R))
        stat(x,u,W,"LBM",g(lambda r:r))
        for s in (.05,.1,.2): stat(x+s*e,u,W,f"LBM + noise, sd {s}",g(lambda r:r+2*s*s*m*(r>0)))
        stat(avg3(m)@x,u,W,"LBM, locally averaged",kav); stat(ch(fbm(S,.75))@e,u,W,"Fractional, H=0.75",g(lambda r:r**1.5))
        for lab in ("uniform","clustered"):
            T=rng.uniform(size=(n,2)) if lab=="uniform" else rng.beta(2,4,size=(n,2)); V=W_knn(T,6); D=dist(T); np.fill_diagonal(D,0); m1=(V*D).sum(); d2=sum(V[i][a]@D[np.ix_(a,a)]@V[i][a] for i in range(n) for a in [np.where(V[i]>0)[0]]); Lt=ch(lbm_cov(T)); x2=Lt@rng.normal(size=(n,R)); u2=Lt@rng.normal(size=(n,R)); stat(x2,u2,V,f"6-NN, {lab} sites",m1/(2*m1-d2))
            X=x2-x2.mean(0); U=u2-u2.mean(0); cs=V.sum(0)-1; print("#  balance terms sd/(nh):",[(cs@q).std().round(3)/m for q in (X*X,X*U)],"mean",(cs@(X*X)).mean().round(3)/m)
