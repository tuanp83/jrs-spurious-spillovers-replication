"""Competing procedures for theta in the regression of y on (1,x,Wx), and for rho. Every function returns arrays over the R samples.
b, se, cv refer to the coefficient of Wx. All procedures are equivariant: adding delta*Wx to y adds delta to b and leaves se and cv unchanged."""
from fgls import *
from scipy import stats
from scipy.optimize import minimize
from cscpc import CSCPC
def ols_t(y,X,j=1):
    n,R=y.shape; B,t=ols_batch(y,X); return B[j],B[j]/t[j],np.full(R,stats.t.ppf(.975,n-len(X)-1))
def block_fe(y,X,g,j=1):
    """fixed effects for the groups g; homoskedastic and group-clustered (CR1) standard errors"""
    G=g.max()+1; n,R=y.shape; P=np.zeros((G,n)); P[g,np.arange(n)]=1; c=P.sum(1)[:,None]; dm=lambda a:a-((P@a)/c)[g]
    Z=np.stack([dm(x) for x in X]); Y=dm(y); A=np.einsum('anr,bnr->rab',Z,Z); Ai=np.linalg.inv(A); b=np.einsum('rab,rb->ra',Ai,np.einsum('anr,nr->ra',Z,Y)); e=Y-np.einsum('anr,ra->nr',Z,b)
    df=n-G-len(X); se=np.sqrt((e**2).sum(0)/df*Ai[:,j,j]); s=np.stack([P@(z*e) for z in Z]); k=Ai[:,j]; q=np.einsum('agr,ra->gr',s,k); sc=np.sqrt((q**2).sum(0)*G/(G-1)*(n-1)/(n-G-len(X)))
    return (b[:,j],se,np.full(R,stats.t.ppf(.975,df))),(b[:,j],sc,np.full(R,stats.t.ppf(.975,G-1)))
def _poly(Zs,W):
    """cross products of z and Wz, demeaned later through the constant"""
    L=[z for z in Zs]+[W@z for z in Zs]; return np.stack(L)
def sdem(y,X,W,lam,j=2,grid=np.r_[np.arange(-.9,.99,.01),.99,.995,.999]):
    """ML of y=D beta+(I-l W)^{-1} eps, D=(1,X). t statistic from the GLS covariance matrix at the estimate, normal critical value"""
    n,R=y.shape; o=np.ones((n,R)); Z=[y,o]+list(X); K=len(Z); C=_poly(Z,W); M=np.einsum('anr,bnr->rab',C,C); M00,M01,M11=M[:,:K,:K],M[:,:K,K:],M[:,K:,K:]
    def at(l):
        Q=M00-l[:,None,None]*(M01+M01.transpose(0,2,1))+l[:,None,None]**2*M11; A=Q[:,1:,1:]; c=Q[:,1:,0]; b=np.linalg.solve(A,c[...,None])[...,0]; return A,b,Q[:,0,0]-(b*c).sum(1)
    ld=np.log(1-grid[:,None]*lam).sum(1).real; L=np.array([v-.5*n*np.log(at(np.full(R,l))[2]) for l,v in zip(grid,ld)]); l=grid[L.argmax(0)]; A,b,rs=at(l); se=np.sqrt(rs/n*np.linalg.inv(A)[:,j,j]); return (b[:,j],se,np.full(R,1.96)),l
def sarar_lr(y,X,W,lam,grid=np.r_[np.arange(-.9,.95,.1),.95,.98,.995]):
    """LR statistic of rho=0 in y=rho Wy+D beta+(I-l W)^{-1}eps; grid followed by local refinement"""
    n,R=y.shape; o=np.ones((n,R)); Z=[y,W@y,o]+list(X); K=len(Z); C=_poly(Z,W); M=np.einsum('anr,bnr->rab',C,C); M00,M01,M11=M[:,:K,:K],M[:,:K,K:],M[:,K:,K:]; M01=M01+M01.transpose(0,2,1); ld=lambda r:np.log(1-r*lam).sum().real
    def prof(l,S):
        Q=M00[S]-l[:,None,None]*M01[S]+l[:,None,None]**2*M11[S]; A=Q[:,2:,2:]; c=Q[:,2:,:2]; return Q[:,:2,:2]-np.einsum('rak,ral->rkl',c,np.linalg.solve(A,c))
    S=np.arange(R); lg=np.array([ld(g) for g in grid]); P=[prof(np.full(R,l),S) for l in grid]; rs=lambda q,r:q[:,0,0]-2*r*q[:,0,1]+r*r*q[:,1,1]
    T=np.array([[lg[a]+lg[b]-.5*n*np.log(rs(P[a],grid[b])) for b in range(len(grid))] for a in range(len(grid))]); out=np.zeros(R); rh=np.zeros(R)
    fr=np.r_[np.arange(-.9,.99,.005),.99,.995,.999]; lf=np.log(1-fr[:,None]*lam).sum(1).real
    for r in range(R):
        s=np.array([r])
        def f(v): 
            l,q=v
            if not(-.98<l<.9995 and -.98<q<.9995): return 1e10
            return -(ld(l)+ld(q)-.5*n*np.log(rs(prof(np.array([l]),s),q)[0]))
        best=1e10
        for i in np.argsort(-T[:,:,r].ravel())[:3]:
            a,b=np.unravel_index(i,T.shape[:2]); m=minimize(f,[grid[a],grid[b]],method='Nelder-Mead',options=dict(xatol=1e-4,fatol=1e-4,initial_simplex=np.array([[grid[a],grid[b]],[grid[a]-.04,grid[b]],[grid[a],grid[b]-.04]]))); 
            if m.fun<best: best=m.fun; rh[r]=m.x[1]
        Q0=np.array([prof(np.array([l]),s)[0,0,0] for l in fr[::2]]); l0=(lf[::2]-.5*n*np.log(Q0)).max(); out[r]=2*(-best-l0)
    return out,rh
class SpatialPlus:
    """spatial+ of Dupont, Wood and Augustin (2022): covariates are replaced by residuals from a thin plate spline; the outcome regression has its own spline. Smoothing by REML"""
    def __init__(s,S):
        n=len(S); T=np.column_stack([np.ones(n),S]); Q=np.linalg.qr(T,mode='complete')[0]; s.B=Q[:,3:]; D=dist(S); np.fill_diagonal(D,1.); K=D**2*np.log(D); K=s.B.T@K@s.B; w,V=np.linalg.eigh((K+K.T)/2); w=np.maximum(w,0); s.w=w/w.max(); s.U=s.B@V; s.g=10.**np.arange(-9,3.01,.25)
    def _reml(s,z,X):
        N=len(z); q=1/(s.w[None]+s.g[:,None]); p=len(X); C=[z]+X; M=np.zeros((len(s.g),z.shape[1],p+1,p+1))
        for i in range(p+1):
            for j in range(i,p+1): M[:,:,i,j]=M[:,:,j,i]=q@(C[i]*C[j])
        if p==0: l=.5*np.log(q).sum(1)[:,None]-.5*N*np.log(M[:,:,0,0]); return l.argmax(0)
        A=M[:,:,1:,1:]; c=M[:,:,1:,0]; Ai=np.linalg.inv(A); b=np.einsum('grab,grb->gra',Ai,c); r=M[:,:,0,0]-(b*c).sum(-1); l=.5*np.log(q).sum(1)[:,None]-.5*np.linalg.slogdet(A)[1]-.5*(N-p)*np.log(r); g=l.argmax(0); i=np.arange(z.shape[1]); return b[g,i],np.sqrt(r[g,i][:,None]/(N-p)*np.einsum('raa->ra',Ai[g,i]))
    def __call__(s,y,X,j=1):
        e=[]
        for x in X: z=s.U.T@x; g=s.g[s._reml(z,[])]; e.append(g/(s.w[:,None]+g)*z)
        b,se=s._reml(s.U.T@y,e); return b[:,j],se[:,j],np.full(y.shape[1],stats.t.ppf(.975,len(y)-5))
def scpc_t(sc,y,X,j,R=None):
    """C-SCPC t test sample by sample; X list of (n,R), constant added"""
    n=len(y); o=np.array([sc(y[:,r],np.column_stack([np.ones(n)]+[x[:,r] for x in X]),j) for r in range(y.shape[1])]); return o[:,0],o[:,1],o[:,2]
def scpc_gls(sc,S,par,y,X,j):
    """C-SCPC after the symmetric GLS transformation of contrasts with variogram parameters par (R,5) (a,t,H,tau,noise); one array of parameters per sample"""
    n,R=y.shape; B=basis(n); h=(np.prod(S.max(0)-S.min(0))/n)**(1/S.shape[1]); out=np.zeros((R,3)); U,inv=np.unique(np.round(par,9),axis=0,return_inverse=True); inv=np.ravel(inv); C,ci=np.unique(U[:,:4],axis=0,return_inverse=True); ci=np.ravel(ci)
    for c,(a,t,H,tau) in enumerate(C):
        Q=np.array([[np.cos(t),np.sin(t)],[-np.sin(t),np.cos(t)]]); D=dist((S/h)@Q.T*np.array([a,1.])/np.sqrt(a)); np.fill_diagonal(D,0); K=B.T@(-.5*(D**2+tau**2)**H)@B; w,V=np.linalg.eigh((K+K.T)/2); w=np.maximum(w,1e-12); V=B@V
        for k in np.where(ci==c)[0]:
            q=1/np.sqrt(w+U[k,4])
            for r in np.where(inv==k)[0]: f=lambda z:V@(q*(V.T@z)); out[r]=sc(f(y[:,r]),np.column_stack([f(x[:,r]) for x in X]),j)
    return out[:,0],out[:,1],out[:,2]
def rate(o,d=0.): return np.mean(abs((o[0]+d)/o[1])>o[2])
