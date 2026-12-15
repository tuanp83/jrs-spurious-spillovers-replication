"""Size and power of competing procedures for theta=0 (SLX) and rho=0 under the six error laws of mc11. x has the law of u.
usage: mc21_methods.py m R [law ...]; saves b, se, cv of every procedure in ../results/mc21_<m>_<law>.npz and prints rejection rates"""
import sys,time
from methods import *
from mc11_feasible import laws
m,R=int(sys.argv[1]),int(sys.argv[2]); n=m*m; S=grid(m,2)[0]; W=W_lattice(m,2,"rook"); lam=np.linalg.eigvals(W).real; F=laws(S,m); L=list(F) if len(sys.argv)<4 else sys.argv[3:]
g=(np.minimum((S*4).astype(int),3)@np.array([4,1])); D=dist(S); np.fill_diagonal(D,0); sc=CSCPC(D); sp=SpatialPlus(S); LBM=np.array([1.,0.,.5,0.,0.]); J={}; DR={}; t0=time.time(); say=lambda *a:print(*a,round(time.time()-t0),file=sys.stderr,flush=True)
for nm in L:
    rng=np.random.default_rng([2121,m,list(F).index(nm)]); f=F[nm]; dr=lambda:(F["LBM"]@rng.normal(size=(n,R))+.1*rng.normal(size=(n,R))) if f is None else f@rng.normal(size=(n,R)); u,x=dr(),dr(); DR[nm]=(u,x,W@x); J[nm]=Job(u,[x,W@x])
run(S,list(J.values())); say("reml")
for nm in L:
    u,x,Wx=DR[nm]; X=[x,Wx]; o={}; o["OLS"]=ols_t(u,X); o["FE"],o["FEc"]=block_fe(u,X,g); o["SDEM"],lh=sdem(u,X,W,lam); o["S+"]=sp(u,X); o["SCPC"]=scpc_t(sc,u,X,2); say(nm,"scpc")
    o["GLS-SCPC"]=scpc_gls(sc,S,np.tile(LBM,(R,1)),u,X,1); j=J[nm]; par=j.par; cr=stats.t.ppf(.975,n-3); o["FGLS"]=(j.b[:,1],j.se[:,1],np.full(R,cr))
    q=Job(u,X); 
    for p,w,V in kernels(S,HG=(.5,),TG=(0.,),AG=[(1.,0.)]):
        z=[V.T@a for a in (u,x,Wx)]; qq=1/w; M=np.array([[qq@(a*b) for b in z] for a in z]).transpose(2,0,1); A=M[:,1:,1:]; c=M[:,1:,0]; Ai=np.linalg.inv(A); b=np.einsum('rab,rb->ra',Ai,c); s2=(M[:,0,0]-(b*c).sum(1))/(n-3); o["GLS"]=(b[:,1],np.sqrt(s2*Ai[:,1,1]),np.full(R,cr))
    o["FGLS-SCPC"]=scpc_gls(sc,S,par,u,X,1); say(nm,"gls-scpc")
    lr0,r0=sarar_lr(u,[x],W,lam); lr1,r1=sarar_lr(u+x,[x],W,lam); say(nm,"sarar")
    np.savez(f"../results/mc21_{m}_{nm}.npz",lr0=lr0,r0=r0,lr1=lr1,r1=r1,lam=lh,par=par,**{k:np.array(v) for k,v in o.items()})
    print(f"{n}|{nm}|"+"|".join(f"{k} {100*rate(v):.1f}/{100*rate(v,.25):.1f}" for k,v in o.items())+f"|SARAR b=0 {100*np.mean(lr0>3.841):.1f} b=1 {100*np.mean(lr1>3.841):.1f} med rho {np.median(r0):.2f} {np.median(r1):.2f}",flush=True)
