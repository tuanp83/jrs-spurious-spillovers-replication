"""Grid of the restricted likelihood. The parameters of the error are drawn from continuous distributions for every sample, so that they are never on the grid;
x has its own, independent parameters, so that x and u have different laws. m x m lattice, rook, y=u.
H~U(0.1,0.9), tau~U(0,2.8), log10 nu~U(-2,1.5), lambda~U(1,3.5), angle~U(0,pi).
Grids: coarse (3 values of H, 2 of tau, 4 of nu, isotropic), paper (default of fgls.py), fine (17 values of H, 7 of tau, 25 of nu, 5 x 6 matrices).
usage: mc30_grid.py m R grid ; mc30_grid.py report m"""
import sys
import fgls
from fgls import *
from scipy import stats
GR={"coarse":dict(HG=(.2,.5,.8),TG=(0.,1.4),AG=[(1.,0.)],NG=np.r_[0,10.**np.arange(-1.,1.1,1.)]),
    "paper":dict(HG=HG,TG=TG,AG=AG,NG=NG),
    "fine":dict(HG=tuple(np.arange(.1,.91,.05).round(2)),TG=(0.,.35,.7,1.05,1.4,2.,2.8),AG=[(1.,0.)]+[(a,t) for a in (1.4,2.,2.6,3.5) for t in np.arange(6)*np.pi/6],NG=np.r_[0,10.**np.arange(-2.5,2.1,.1875)])}
def pars(R,rng): return np.column_stack([rng.uniform(1,3.5,R),rng.uniform(0,np.pi,R),rng.uniform(.1,.9,R),rng.uniform(0,2.8,R),10**rng.uniform(-2,1.5,R)])
def covm(S,h,p):
    a,t,H,tau,nz=p; Q=np.array([[np.cos(t),np.sin(t)],[-np.sin(t),np.cos(t)]]); D2=dist((S/h)@Q.T*np.array([a,1.])/np.sqrt(a))**2; np.fill_diagonal(D2,0); K=-.5*(D2+tau**2)**H; K+=2*(D2.max()+tau**2)**H; K[np.diag_indices(len(S))]+=nz; return K
def sample(m,R):
    rng=np.random.default_rng([3030,m]); S=grid(m,2)[0]; n=m*m; h=(np.prod(S.max(0)-S.min(0))/n)**.5; pu,px=pars(R,rng),pars(R,rng); u=np.zeros((n,R)); x=np.zeros((n,R)); W=W_lattice(m,2,"rook"); T=np.zeros((R,4))
    for r in range(R):
        Lu=np.linalg.cholesky(covm(S,h,pu[r])); u[:,r]=Lu@rng.normal(size=n); x[:,r]=np.linalg.cholesky(covm(S,h,px[r]))@rng.normal(size=n)
        X=np.column_stack([np.ones(n),x[:,r],W@x[:,r],W@(W@x[:,r])]); Z=solve_triangular(Lu,np.column_stack([u[:,r],X]),lower=True); y,Z=Z[:,0],Z[:,1:]
        A=np.linalg.inv(Z[:,:3].T@Z[:,:3]); b=A@(Z[:,:3].T@y); e=y-Z[:,:3]@b; s2=e@e/(n-3); e4=y-Z@np.linalg.lstsq(Z,y,rcond=None)[0]; e2=y-Z[:,:2]@np.linalg.lstsq(Z[:,:2],y,rcond=None)[0]; T[r]=b[2],np.sqrt(s2*A[2,2]),(e2@e2-e4@e4)/2/(e4@e4/(n-4)),0
    return S,W,u,x,pu,px,T
if __name__=="__main__":
    if sys.argv[1]!="report":
        m,R,g=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3]; S,W,u,x,pu,px,T=sample(m,R); Wx=W@x; a,b=Job(u,[x,Wx]),Job(u,[x,Wx,W@Wx],2); k=dict(GR[g]); fgls.NG=k.pop("NG"); run(S,[a,b],**k); t=ols_batch(u,[x,Wx])
        np.savez(f"../results/mc30_{m}_{g}.npz",b=a.b,se=a.se,F=b.F,par=a.par,pu=pu,px=px,T=T,tols=t[1][1],bols=t[0][1]); print("done",m,g,flush=True)
    else:
        m=int(sys.argv[2]); n=m*m; c=stats.t.ppf(.975,n-3); cf=stats.f.ppf(.95,2,n-4); print("n|grid|set|R|rej OLS|rej GLS true|rej FGLS|rej F true|rej FAR|sd ratio FGLS/GLS|se ratio|median |H-H0||")
        for g in ("coarse","paper","fine"):
            z=np.load(f"../results/mc30_{m}_{g}.npz"); T,pu=z["T"],z["pu"]; t=z["b"][:,1]/z["se"][:,1]; t0=T[:,0]/T[:,1]
            for lab,i in (("all",pu[:,2]>0),("H<.37",pu[:,2]<.367),("H mid",(pu[:,2]>=.367)&(pu[:,2]<.633)),("H>.63",pu[:,2]>=.633),("nu<.3",pu[:,4]<.3),("nu>=.3",pu[:,4]>=.3),("lam<2",pu[:,0]<2),("lam>=2",pu[:,0]>=2)):
                print(f"{n}|{g}|{lab}|{i.sum()}|"+"|".join(f"{v:.3f}" for v in (np.mean(abs(z['tols'][i])>1.96),np.mean(abs(t0[i])>c),np.mean(abs(t[i])>c),np.mean(T[i,2]>cf),np.mean(z['F'][i]>cf),np.sqrt(np.mean((z['b'][i,1]/T[i,1])**2)/np.mean(t0[i]**2)),np.median(z['se'][i,1]/T[i,1]),np.median(abs(z['par'][i,2]-pu[i,2])))),flush=True)
