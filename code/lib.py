"""Shared functions. All fields are exact draws of Levy-Brownian motion (LBM) on the sampled sites."""
import numpy as np, itertools
from scipy.linalg import cholesky, solve_triangular, eigvalsh
def grid(m,d):
    g=(np.arange(m)+.5)/m
    return np.array(list(itertools.product(g,repeat=d))), np.array(list(itertools.product(range(m),repeat=d)))
def stencil(name):
    if name=="nn1": return [(-1,),(1,)]
    if name=="k2": return [(-2,),(-1,),(1,),(2,)]
    if name=="rook": return [p for p in itertools.product((-1,0,1),repeat=2) if abs(p[0])+abs(p[1])==1]
    if name=="queen": return [p for p in itertools.product((-1,0,1),repeat=2) if any(p)]
    if name=="six": return [p for p in itertools.product((-1,0,1),repeat=3) if sum(map(abs,p))==1]
def W_lattice(m,d,name):
    """equal weights over the stencil neighbours lying inside the lattice, rows normalised"""
    _,J=grid(m,d); n=m**d; W=np.zeros((n,n)); mult=m**np.arange(d-1,-1,-1)
    for k in stencil(name):
        T=J+np.array(k); ok=((T>=0)&(T<m)).all(1)
        W[np.where(ok)[0],T[ok]@mult]=1.
    return W/W.sum(1,keepdims=True)
def W_knn(S,k):
    D=dist(S); np.fill_diagonal(D,np.inf); idx=np.argsort(D,1)[:,:k]; n=len(S)
    W=np.zeros((n,n)); W[np.repeat(np.arange(n),k),idx.ravel()]=1./k; return W
def dist(S): 
    q=(S**2).sum(1); return np.sqrt(np.maximum(q[:,None]+q[None]-2*S@S.T,0))
def lbm_cov(S):
    r=np.sqrt((S**2).sum(1)); D=dist(S); np.fill_diagonal(D,0); return .5*(r[:,None]+r[None]-D)
def kappa(name):
    P=np.array(stencil(name),float); m1=np.linalg.norm(P,axis=1).mean()
    D=np.linalg.norm(P[:,None]-P[None],axis=-1).mean(); return m1/(2*m1-D)
def ols_batch(Y,Xs):
    """column-wise OLS: Y (n,R); Xs list of (n,R); intercept included. returns B (k,R), t (k,R)"""
    n,R=Y.shape; Z=np.stack([x-x.mean(0) for x in Xs]); y=Y-Y.mean(0)
    A=np.einsum('anr,bnr->rab',Z,Z); c=np.einsum('anr,nr->ra',Z,y); Ai=np.linalg.inv(A)
    B=np.einsum('rab,rb->ra',Ai,c); e=y-np.einsum('anr,ra->nr',Z,B)
    s2=(e**2).sum(0)/(n-len(Xs)-1); se=np.sqrt(s2[:,None]*np.einsum('raa->ra',Ai)); return B.T,(B/se).T
def tsls_batch(Y,End,Xs,Zs):
    """2SLS with one endogenous regressor End, exogenous Xs, excluded Zs, intercept. classical se. coefficients [End,Xs]; cov"""
    n,R=Y.shape; c=lambda a:a-a.mean(0)
    Q=np.stack([c(z) for z in Xs+Zs]); X=np.stack([c(End)]+[c(x) for x in Xs]); y=c(Y)
    QQ=np.einsum('anr,bnr->rab',Q,Q); QX=np.einsum('anr,bnr->rab',Q,X); Qy=np.einsum('anr,nr->ra',Q,y)
    H=np.linalg.solve(QQ,QX); A=np.einsum('rba,rbc->rac',QX,H); b=np.linalg.solve(A,np.einsum('rba,rb->ra',H,Qy)[...,None])[...,0]
    e=y-np.einsum('anr,ra->nr',X,b); s2=(e**2).sum(0)/(n-len(X)-1); return b, s2[:,None,None]*np.linalg.inv(A)
