"""Python port of the C-SCPC t-test of Mueller and Watson (2022, 2023), following the Matlab code in their open
replication files (doi:10.5281/zenodo.11199509). 5 per cent level unless stated."""
import numpy as np
from scipy import stats
from scipy.special import gammaln
_x,_w=np.polynomial.legendre.leggauss(40); GX=(_x+1)/2; GW=_w/2
def cbar(rho,D):
    iu=np.tril_indices(len(D),-1); v=D[iu]; f=lambda c:np.exp(-c*v).mean(); c0=c1=10.
    while f(c0)<=rho: c1=c0; c0/=2
    while f(c1)>=rho and c1<=10000: c0=c1; c1*=2
    while c1-c0>1e-3:
        m=np.sqrt(c0*c1)
        if f(m)<rho: c1=m
        else: c0=m
    return np.sqrt(c0*c1)
def rejp(cv,Om):
    """rejection probabilities for a stack of matrices Om (m,q+1,q+1); cv is on the cv/sqrt(q) scale"""
    A=Om.copy(); A[:,1:,:]*=-cv**2; w=np.sort(np.linalg.eigvals(A).real,axis=1)[:,::-1]; eta=-w[:,1:]/w[:,:1]
    a=1-GX**2; b=1+eta[:,None,:]/a[None,:,None]; return (2/np.pi)*((1/np.sqrt(a*np.prod(b,2)))@GW)
def findcv(Om,al,q):
    O=Om[:,:q+1,:q+1]; ic=0
    while True:
        lo=hi=stats.t.ppf(1-al/2,q)/np.sqrt(q)
        while rejp(hi,O[ic:ic+1])[0]>al: lo=hi; hi+=1/np.sqrt(q)
        m=(lo+hi)/2
        while hi-lo>1e-3/np.sqrt(q):
            m=(lo+hi)/2
            if rejp(m,O[ic:ic+1])[0]>al: lo=m
            else: hi=m
        j=int(np.argmax(rejp(m,O)))
        if j==ic or rejp(m,O)[j]<=al+1e-4: return m*np.sqrt(q)
        ic=j
class CSCPC:
    def __init__(s,D,rho=.03,al=.05,qmax=20):
        n=len(D); cb=cbar(rho,D); cm=cbar(1e-5,D); nc=max(2,int(np.ceil(np.log(cm/cb)/np.log(1.2)))); s.al=al; s.n=n
        S0=np.exp(-cb*D); S0=S0-S0.mean(0); S0=S0-S0.mean(1,keepdims=True); w,V=np.linalg.eigh((S0+S0.T)/2); W=np.column_stack([np.ones(n)/np.sqrt(n),V[:,::-1][:,:qmax]])
        s.Sg=[np.exp(-cb*1.2**i*D) for i in range(nc)]; Om=np.array([W.T@A@W for A in s.Sg])
        cv=np.array([findcv(Om,al,q) for q in range(1,qmax+1)]); q=np.arange(1,qmax+1); L=cv/np.sqrt(q)*np.exp(gammaln((q+1)/2)-gammaln(q/2)); s.q=int(q[np.argmin(L)]); s.cv=cv[s.q-1]; s.r=W[:,1:s.q+1]
    def __call__(s,y,X,j):
        """t statistic and critical value for coefficient j of the regression of y on X (no constant added)"""
        n=s.n; XX=np.linalg.inv(X.T@X); b=XX@X.T@y; u=y-X@b; e=n*(X*u[:,None])@XX[:,j]; e=e-e.mean(); sh=np.sqrt(((s.r.T@e)**2).sum()/s.q); se=sh/np.sqrt(n)
        x=X[:,j]; Z=np.delete(X,j,1)
        if Z.shape[1]: x=x-Z@np.linalg.lstsq(Z,x,rcond=None)[0]
        V=np.column_stack([x,Z]); t=x[:,None]*s.r; t=t-V@np.linalg.lstsq(V,t,rcond=None)[0]; We=np.column_stack([np.abs(x)/np.sqrt(n),np.where(x>=0,1.,-1.)[:,None]*t])
        Om=np.array([We.T@(A@We) for A in s.Sg]); cv=max(s.cv,findcv(Om,s.al,s.q)); return b[j],se,cv
def lbm_gls(D):
    """symmetric pseudo-inverse square root of the demeaned LBM covariance matrix"""
    S=.5*(D[:,:1]+D[:1]-D); S=S-S.mean(0); S=S-S.mean(1,keepdims=True); w,V=np.linalg.eigh((S+S.T)/2); k=w>1e-10; return (V[:,k]/np.sqrt(w[k]))@V[:,k].T
