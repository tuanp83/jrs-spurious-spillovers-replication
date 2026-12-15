"""How persistent must the data be? Stationary x and u with covariance exp(-c|s-r|)/(2c) on the unit square, rook weights, R=1000.
1/c is the correlation length as a share of the side of the region. b=theta=rho=0."""
from mc7_true_effects import *
from scipy import stats
rng=np.random.default_rng(1212); print("c|n|corr neighbours|s.d. of slope|iid s.d.|theta on chat|median kappa hat|2SLS rho q25|q50|q75|QML rho|SDM rho|med |ADI|/|chat| SAR|rej OLS theta|rej OLS slope|rej 2SLS rho")
for m in (16,32,64):
    S,_=grid(m,2); n=m*m; W=W_lattice(m,2,"rook"); lam=spec(W); D=dist(S); np.fill_diagonal(D,0); c_=lambda a:a-a.mean(0)
    for c in (1,5,20,100):
        L=cholesky(np.exp(-c*D)/(2*c)+1e-12*np.eye(n),lower=True); x,u=L@rng.normal(size=(n,R)),L@rng.normal(size=(n,R)); Wx=W@x; W2=W@Wx; Wu=W@u; sx=(c_(x)**2).sum(0); cu=(c_(x)*c_(u)).sum(0)/sx; dx=c_(Wx-x); a=(c_(x)*dx).sum(0); kh=-a/((dx**2).sum(0)-a*a/sx)
        B,t=ols_batch(u,[x,Wx]); _,t1=ols_batch(u,[x]); b,V=tsls_batch(u,Wu,[x],[Wx,W2]); rs,bb=qml(u,Wu,[x],lam); g0=(1/(1-rs[:,None]*lam)).mean(1); rd,_=qml(u,Wu,[x,Wx],lam); cr=1.96
        o=[np.exp(-c/m),cu.std(),n**-.5,(B[1]*cu).sum()/(cu**2).sum(),np.median(kh),*np.percentile(b[:,0],[25,50,75]),np.median(rs),np.median(rd),np.median(abs(bb[0]*g0))/np.median(abs(cu)),np.mean(abs(t[1])>cr),np.mean(abs(t1[0])>cr),np.mean(abs(b[:,0]/np.sqrt(V[:,0,0]))>cr)]
        print(f"{c}|{n}|"+"|".join(f"{v:.3f}" for v in o),flush=True)
