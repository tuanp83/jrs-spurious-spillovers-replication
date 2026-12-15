"""(a) two regressors: x1=L1+e (noise variance .16/m, so that the local law is fixed), x2=L1+L2, u LBM: matrix K_g of the SLX regression against simulation. (b) disc weights of growing radius on a 64x64 lattice.
(c) x i.i.d., u Levy-Brownian, queen weights: kappa-hat describes the division although x is not persistent."""
from mc7_true_effects import *
import sys
rng=np.random.default_rng(1818); md=np.median; R=1000
part=sys.argv[1]
if part=="vector":
    P=np.array(stencil("rook"),float); mu=np.linalg.norm(P,axis=1).mean(); De=np.linalg.norm(P[:,None]-P[None],axis=-1).mean(); s2=.25; print("n|K_g (11,12,21,22)|median Khat|slopes of theta_j on c_k|slopes of b_j on c_k|I-K_g (11,12,21,22)|rej theta1|rej theta2")
    for m in (16,32,64):
        S,_=grid(m,2); n=m*m; W=W_lattice(m,2,"rook"); L=cholesky(lbm_cov(S)+1e-12*np.eye(n),lower=True); z=lambda: L@rng.normal(size=(n,R)); l1=z(); x1=l1+.4/m**.5*rng.normal(size=(n,R)); x2=l1+z(); u=z(); nu=.16
        G=lambda r,p:np.array([[r+2*nu*p,r],[r,2*r]]); Mg=G(mu,1.); Om=Mg-.5*G(De,1-s2); Kg=.5*np.linalg.solve(Om,Mg)
        c_=lambda a:a-a.mean(0); X=np.stack([c_(x1),c_(x2)]); D=np.stack([c_(W@x1-x1),c_(W@x2-x2)]); U=c_(u); Sxx=np.einsum('anr,bnr->rab',X,X); Sxd=np.einsum('anr,bnr->rab',X,D); Sdd=np.einsum('anr,bnr->rab',D,D); Sp=Sdd-np.einsum('rba,rbc->rac',Sxd,np.linalg.solve(Sxx,Sxd)); Kh=-np.linalg.solve(Sp,np.swapaxes(Sxd,1,2)); c=np.linalg.solve(Sxx,np.einsum('anr,nr->ra',X,U)[...,None])[...,0]
        B,t=ols_batch(u,[x1,x2,W@x1,W@x2]); sl=lambda a:np.linalg.lstsq(c,a.T,rcond=None)[0].T; f=lambda a:" ".join(f"{v:.3f}" for v in np.ravel(a)); print(f"{n}|{f(Kg)}|{f(md(Kh,0))}|{f(sl(B[2:]))}|{f(sl(B[:2]))}|{f(np.eye(2)-Kg)}|{np.mean(abs(t[2])>1.96):.3f}|{np.mean(abs(t[3])>1.96):.3f}",flush=True)
elif part=="width":
    m=64; S,J=grid(m,2); n=m*m; D=dist(S)*m; np.fill_diagonal(D,0); C=lbm_cov(S); L=cholesky(C+1e-12*np.eye(n),lower=True); x,u=L@rng.normal(size=(n,R)),L@rng.normal(size=(n,R)); X=x-x.mean(0); sx=(X*X).sum(0); cu=(X*u).sum(0)/sx; sl=lambda a:(a@cu)/(cu@cu); CX=C@X; q=lambda a:"/".join(f"{v:.2f}" for v in np.percentile(a,[25,50,75]))
    print("radius|radius share of side|neighbors|corr|kappa_W|median khat|median khat_Omega|S|slope theta|slope b|rej theta|rej b|2SLS rho|SAR rho|SDM rho|med |ADI SAR||med|chat|")
    for r in (1,2,3,5,8,13,20,32):
        W=((D<=r+1e-9)&(D>0)).astype(float); dg=W.sum(1); W/=dg[:,None]; sq=np.sqrt(dg); Ws=W*sq[:,None]/sq; lam=np.linalg.eigvalsh((Ws+Ws.T)/2); g=np.arange(-r,r+1); K=np.array([(a,b) for a in g for b in g if 0<a*a+b*b<=r*r+1e-9],float); e=np.linalg.norm(K,axis=1).mean(); e2=np.mean([np.linalg.norm(K-k,axis=1).mean() for k in K]); Wx=W@x; d=Wx-x; d=d-d.mean(0); a=(X*d).sum(0); Sp=(d*d).sum(0)-a*a/sx; kh=-a/Sp; kO=kh+sx/Sp*(d*CX).sum(0)/(X*CX).sum(0)
        B,t=ols_batch(u,[x,Wx]); b,_=tsls_batch(u,W@u,[x],[Wx,W@Wx]); rs,bb=qml(u,W@u,[x],lam); rd,_=qml(u,W@u,[x,Wx],lam); g0=(1/(1-rs[:,None]*lam)).mean(1)
        print(f"{r}|{r/m:.3f}|{len(K)}|{md([np.corrcoef(x[:,j],Wx[:,j])[0,1] for j in range(R)]):.3f}|{e/(2*e-e2):.3f}|{md(kh):.3f}|{md(kO):.3f}|{md(a/sx):.3f}|{sl(B[1]):.3f}|{sl(B[0]):.3f}|{np.mean(abs(t[1])>1.96):.3f}|{np.mean(abs(t[0])>1.96):.3f}|{q(b[:,0])}|{q(rs)}|{q(rd)}|{md(abs(bb[0]*g0)):.3f}|{md(abs(cu)):.3f}",flush=True)
else:
    print("x|n|corr|median khat|S|slope theta|slope b|sd c|sd theta|rej theta|rej c")
    for m in (16,32,64):
        S,_=grid(m,2); n=m*m; W=W_lattice(m,2,"queen"); L=cholesky(lbm_cov(S)+1e-12*np.eye(n),lower=True); x=rng.normal(size=(n,R)); u=L@rng.normal(size=(n,R)); X=x-x.mean(0); d=W@x-x; d=d-d.mean(0); sx=(X*X).sum(0); a=(X*d).sum(0); kh=-a/((d*d).sum(0)-a*a/sx); cu=(X*u).sum(0)/sx; B,t=ols_batch(u,[x,W@x]); _,t1=ols_batch(u,[x]); sl=lambda v:(v@cu)/(cu@cu); print(f"iid|{n}|{np.corrcoef(x[:,0],(W@x)[:,0])[0,1]:.3f}|{md(kh):.3f}|{md(a/sx):.3f}|{sl(B[1]):.3f}|{sl(B[0]):.3f}|{cu.std():.4f}|{B[1].std():.4f}|{np.mean(abs(t[1])>1.96):.3f}|{np.mean(abs(t1[0])>1.96):.3f}",flush=True)
