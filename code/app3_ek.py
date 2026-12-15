"""Second data set: income per worker in 91 countries (Ertur and Koch 2007, JAE Data Archive). Published SDM by ML, then SLX, GLS and QML with the error covariance.
Distances are chords through the sphere, so that (|s-r|^2+tau^2)^H is a valid variogram for all H in (0,1). Isotropic family of fgls.py."""
from fgls import *
from scipy import stats
a=np.loadtxt('../data/ertur_koch_data91.txt'); n=len(a); lo,la=np.radians(a[:,0]),np.radians(a[:,1]); y,s,g=a[:,3],a[:,5],a[:,6]
gc=np.arccos(np.clip(np.sin(la)[:,None]*np.sin(la)[None]+np.cos(la)[:,None]*np.cos(la)[None]*np.cos(lo[:,None]-lo[None]),-1,1)); np.fill_diagonal(gc,0); P=np.column_stack([np.cos(la)*np.cos(lo),np.cos(la)*np.sin(lo),np.sin(la)]); Dc=dist(P); np.fill_diagonal(Dc,0)
B=basis(n); GR=np.round(np.arange(-.95,.996,.005),3); NGx=np.r_[0,10.**np.arange(-2.5,2.01,.125)]; h=np.sort(Dc+9*np.eye(n),1)[:,0].mean()
for nm in ("W1","W2"):
    d=gc*6378.0; W=np.where(d>0,1/np.where(d>0,d,1)**2,0) if nm=="W1" else np.where(d>0,np.exp(-2*d/1000.),0); W=W/W.sum(1,keepdims=True); lam=np.linalg.eigvals(W).real; LD=np.log(1-GR[:,None]*lam).sum(1); X=np.column_stack([s,g]); WX=W@X; c=lambda z:z-z.mean(0)
    def ml(D,yy=y):
        A=np.column_stack([np.ones(n),D]); M=np.eye(n)-A@np.linalg.pinv(A); e0,e1=M@yy,M@(W@yy); l=LD-.5*n*np.log(e0@e0-2*GR*(e0@e1)+GR**2*(e1@e1)); r=GR[l.argmax()]; b=np.linalg.lstsq(A,yy-r*(W@yy),rcond=None)[0]; return r,b,2*(l.max()-l[abs(GR).argmin()])
    r,b,q=ml(np.column_stack([X,WX])); print(nm,f"SDM ML: rho {r:.3f} const {b[0]:.3f} ln s {b[1]:.3f} ln ngd {b[2]:.3f} W ln s {b[3]:.3f} W ln ngd {b[4]:.3f} LR0 {q:.1f} total {(b[1]+b[3])/(1-r):.2f} {(b[2]+b[4])/(1-r):.2f}")
    print("  corr with neighbors: y %.2f s %.2f g %.2f"%tuple(np.corrcoef(z,W@z)[0,1] for z in (y,s,g)))
    S1,Dd=c(X),c(WX-X); Sxx=S1.T@S1; Sxd=S1.T@Dd; Sdd=Dd.T@Dd; K=-np.linalg.solve(Sdd-Sxd.T@np.linalg.solve(Sxx,Sxd),Sxd.T); print("  kappa matrix",K.round(2).tolist()); 
    for v,k in ((s,"s"),(g,"g")): x=c(v); dd=c(W@v-v); a1,a2,a3=x@x,x@dd,dd@dd; kh=-a2/(a3-a2**2/a1); print(f"  {k}: kappa {kh:.3f} S {a2/a1:.3f} own weight {1-kh*(1+a2/a1):.3f}")
    A=np.column_stack([np.ones(n),X,WX]); bo=np.linalg.lstsq(A,y,rcond=None)[0]; e=y-A@bo; se=np.sqrt(e@e/(n-5)*np.diag(np.linalg.inv(A.T@A))); print("  SLX OLS",bo[1:].round(3),se[1:].round(3))
    def fit(H,t,nu,Z,yy): Kc=B.T@(-.5*((Dc/h)**2+t*t)**H)@B+nu*np.eye(n-1); L=cholesky(Kc,lower=True); T=solve_triangular(L,B.T@np.column_stack([yy,W@yy,Z]),lower=True); Zt=T[:,2:]; G=np.linalg.inv(Zt.T@Zt); R=T[:,:2]-Zt@(G@(Zt.T@T[:,:2])); Q=R.T@R; return -np.log(np.diag(L)).sum()+.5*np.linalg.slogdet(G)[1],Q,G@(Zt.T@T[:,:2]),G
    for lab,Z in (("SLX/SDM",np.column_stack([X,WX])),("SAR",X)):
        N=n-1-Z.shape[1]; best=None; prof=np.full(len(GR),-np.inf); b0=None
        for H in HG:
            for t in TG:
                for nu in NGx:
                    l,Q,bb,G=fit(H,t,nu,Z,y); rs=Q[0,0]-2*GR*Q[0,1]+GR**2*Q[1,1]; p=LD+l-.5*N*np.log(rs); prof=np.maximum(prof,p); i=p.argmax(); j0=abs(GR).argmin()
                    if best is None or p[i]>best[0]: best=(p[i],H,t,nu,GR[i],bb[:,0]-GR[i]*bb[:,1])
                    if b0 is None or p[j0]>b0[0]: b0=(p[j0],H,t,nu,bb[:,0],np.sqrt(np.diag(G)*Q[0,0]/N))
        ci=GR[2*(prof.max()-prof)<3.841]; print("  FGLS",lab,"H %.2f tau %.1f nu %.3f"%b0[1:4],b0[4].round(3),b0[5].round(3)); print("  FQML",lab,"rho %.3f set [%.2f,%.2f] LR(0) %.2f"%(best[4],ci.min(),ci.max(),2*(prof.max()-prof[abs(GR).argmin()])),"H %.2f tau %.1f nu %.3f"%best[1:4],best[5].round(3))
        l,Q,bb,G=fit(.5,0,1e5,Z,y); rs=Q[0,0]-2*GR*Q[0,1]+GR**2*Q[1,1]; p=LD+l-.5*N*np.log(rs); print("  independent error (nu=1e5): rho %.3f, 2 x loglik below the joint maximum %.1f; FGLS with rho=0 below it %.1f"%(GR[p.argmax()],2*(prof.max()-p.max()),2*(prof.max()-prof[abs(GR).argmin()])))
        l,Q,bb,G=fit(.5,0,0,Z,y); print("  LBM-GLS",lab,bb[:,0].round(3),np.sqrt(np.diag(G)*Q[0,0]/N).round(3),"2 x loglik gap %.1f"%(2*(b0[0]-(l+LD[abs(GR).argmin()]-.5*N*np.log(Q[0,0])))))
