"""QML on larger planar lattices (rook) and the approximation 1-rho = (C_n/A_n) G_n(1-rho). LBM x and u. R=500."""
import sys
from mc7_true_effects import *
import scipy.sparse as sp, scipy.sparse.linalg
R=500; rng=np.random.default_rng(1313); md=np.median
def spectrum(m):
    """eigenvalues of the row-normalized rook matrix through its symmetric version"""
    W=W_lattice(m,2,"rook"); deg=np.round(1/W.max(1)); A=(W>0)*1.; H=A/np.sqrt(deg[:,None]*deg[None]); return sp.csr_matrix(W),np.linalg.eigvalsh(H)
def ABC(y,d,X):
    c=lambda a:a-a.mean(0); Z=np.stack([c(x) for x in X]); G=np.einsum('anr,bnr->rab',Z,Z); r=lambda v:c(v)-np.einsum('anr,ra->nr',Z,np.linalg.solve(G,np.einsum('anr,nr->ra',Z,c(v))[...,None])[...,0]); a,b=r(y),r(d); n=len(y); return (a*a).sum(0)/n,-(a*b).sum(0)/n,(b*b).sum(0)/n
print("n|rho|b|SAR: rho|ADI|ATI-T|ATI-cy|simple ratio q25|q50|q75|refined ratio q25|q50|q75|G_n|SDM: rho|b|theta|ADI|ATI-T|refined ratio")
for m in (32,64,128):
    S,_=grid(m,2); n=m*m; W,lam=spectrum(m); L=cholesky(lbm_cov(S)+1e-12*np.eye(n),lower=True,overwrite_a=True); x=L@rng.normal(size=(n,R)); u=L@rng.normal(size=(n,R)); del L; Wx=W@x; c=lambda a:a-a.mean(0); sx=(c(x)**2).sum(0); cu=(c(x)*c(u)).sum(0)/sx
    for r0,b0 in ((0,0),(0,1),(.5,1)):
        y=sp.linalg.spsolve((sp.eye(n)-r0*W).tocsc(),b0*x+u) if r0 else b0*x+u; Wy=W@y; d=Wy-y; tot=(b0+cu)/(1-r0); cy=(c(x)*c(y)).sum(0)/sx; o=[]
        for X in ([x],[x,Wx]):
            rs,bb=qml(y,Wy,X,lam); A,B,C=ABC(y,d,X); T0=(1/(1-rs[:,None]*lam)).mean(1); T1=(lam/(1-rs[:,None]*lam)).mean(1); G=T1; rat=(1-rs)*A/(C*(G+1)-B); at=bb.sum(0)/(1-rs); ad=bb[0]*T0+(bb[1]*T1 if len(X)>1 else 0)
            if len(X)==1: o+=[md(rs),md(ad),md(abs(at-tot)),md(abs(at-cy)),*np.percentile((1-rs)*A/(C*G),[25,50,75]),*np.percentile(rat,[25,50,75]),md(G)]
            else: o+=[md(rs),md(bb[0]),md(bb[1]),md(ad),md(abs(at-tot)),md(rat)]
        print(f"{n}|{r0}|{b0}|"+"|".join(f"{v:.3f}" for v in o),flush=True)
