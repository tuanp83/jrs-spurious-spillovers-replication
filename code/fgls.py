"""Feasible GLS. Generalized covariance of the error: -(|A(s-r)|^2+tau^2)^H/2 plus independent noise, distances in units of the average spacing.
H: long-range exponent; tau: smoothness at short distances; A: rotation and stretching of one axis. All are chosen by restricted likelihood
on a grid, separately for each sample. The t and F statistics are the usual GLS statistics at the estimate."""
import numpy as np, itertools
from lib import *
HG=(.1,.2,.3,.4,.5,.6,.7,.8,.9); TG=(0.,.7,1.4,2.8); NG=np.r_[0,10.**np.arange(-2.5,2.1,.5)]
AG=[(1.,0.)]+[(a,t) for a in (2.,3.5) for t in np.arange(4)*np.pi/4]
def basis(n):
    B=np.zeros((n,n-1))
    for j in range(1,n): B[:j,j-1]=1; B[j,j-1]=-j; B[:,j-1]/=np.sqrt(j*(j+1))
    return B
def kernels(S,HG=HG,TG=TG,AG=AG):
    """yields (parameters, eigenvalues, n x (n-1) matrix V): V'z are the eigen-coordinates of the contrasts of z"""
    n=len(S); B=basis(n); h=(np.prod(S.max(0)-S.min(0))/n)**(1/S.shape[1])
    for a,t in AG:
        Q=np.array([[np.cos(t),np.sin(t)],[-np.sin(t),np.cos(t)]]); D=dist((S/h)@Q.T*np.array([a,1.])/np.sqrt(a)); np.fill_diagonal(D,0)
        for H in HG:
            for tau in TG:
                K=B.T@(-.5*(D**2+tau**2)**H)@B; w,V=np.linalg.eigh((K+K.T)/2); yield (a,t,H,tau),np.maximum(w,1e-12),B@V
class Job:
    """REML over the grid for R samples. Y (n,R); Xs list of (n,R); drop: number of last regressors tested by F"""
    def __init__(s,Y,Xs,drop=0):
        n,R=Y.shape; s.Z=[Y]+list(Xs); s.p=len(Xs); s.N=n-1; s.drop=drop; s.l=np.full(R,-np.inf); s.b=np.zeros((R,s.p)); s.se=np.zeros((R,s.p)); s.F=np.zeros(R); s.par=np.zeros((R,5))
    def step(s,par,w,V,cache=None):
        p,R=s.p,s.Z[0].shape[1]; cache={} if cache is None else cache
        for a in s.Z:
            if id(a) not in cache: cache[id(a)]=V.T@a
        z=[cache[id(a)] for a in s.Z]; q=1/(w[None]+NG[:,None]); M=np.zeros((len(NG),R,p+1,p+1))
        for i in range(p+1):
            for j in range(i,p+1): M[:,:,i,j]=M[:,:,j,i]=q@(z[i]*z[j])
        A=M[:,:,1:,1:]; c=M[:,:,1:,0]; Ai=np.linalg.inv(A); b=np.einsum('grab,grb->gra',Ai,c); rss=M[:,:,0,0]-(b*c).sum(-1)
        l=.5*np.log(q).sum(1)[:,None]-.5*np.linalg.slogdet(A)[1]-.5*(s.N-p)*np.log(rss); g=l.argmax(0); r=np.arange(R); k=np.where(l[g,r]>s.l)[0]
        if len(k)==0: return
        gk=g[k]; s.l[k]=l[gk,k]; s.b[k]=b[gk,k]; s.se[k]=np.sqrt(rss[gk,k][:,None]/(s.N-p)*np.einsum('kaa->ka',Ai[gk,k])); s.par[k]=np.column_stack([np.tile(par,(len(k),1)),NG[gk]])
        if s.drop:
            m=p-s.drop; A0=A[gk,k][:,:m,:m]; c0=c[gk,k][:,:m]; r0=M[gk,k,0,0]-(c0*np.linalg.solve(A0,c0[...,None])[...,0]).sum(1); s.F[k]=(r0-rss[gk,k])/s.drop/(rss[gk,k]/(s.N-p))
def run(S,jobs,**kw):
    for par,w,V in kernels(S,**kw):
        cache={}
        for j in jobs: j.step(par,w,V,cache)
    return jobs
