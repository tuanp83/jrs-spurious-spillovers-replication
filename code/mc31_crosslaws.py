"""Competing procedures of mc21_methods.py on the lattice with queen weights and with x and u of different laws.
usage: mc31_crosslaws.py m R [pair index ...]; saves b, se, cv of every procedure in ../results/mc31_<m>_<u>_<x>.npz"""
import sys,time
from methods import *
from mc11_feasible import laws
from mc9_size_fn import gls
PAIRS=(("LBM","noise"),("noise","LBM"),("LTU","H75"),("H75","LTU"),("avg","aniso"),("aniso","avg"))
if __name__=="__main__":
    m,R=int(sys.argv[1]),int(sys.argv[2]); ix=[int(a) for a in sys.argv[3:]] or range(6); n=m*m; S=grid(m,2)[0]; W=W_lattice(m,2,"queen"); lam=np.linalg.eigvals(W).real
    g=(np.minimum((S*4).astype(int),3)@np.array([4,1])); D=dist(S); np.fill_diagonal(D,0); sc=CSCPC(D); sp=SpatialPlus(S); F=laws(S,m); LBM=np.array([1.,0.,.5,0.,0.]); Li=solve_triangular(F["LBM"],np.eye(n),lower=True); J={}; DR={}; t0=time.time(); say=lambda *a:print(*a,round(time.time()-t0),file=sys.stderr,flush=True); cr=stats.t.ppf(.975,n-3)
    for i in ix:
        rng=np.random.default_rng([3131,m,i]); a,b=PAIRS[i]; dr=lambda k:(F["LBM"]@rng.normal(size=(n,R))+.1*rng.normal(size=(n,R))) if F[k] is None else F[k]@rng.normal(size=(n,R)); u,x=dr(a),dr(b); Wx=W@x; DR[i]=(u,x,Wx); y1=np.linalg.solve(np.eye(n)-.5*W,x+u); J[i]=(Job(u,[x,Wx]),Job(u,[x,Wx,W@Wx],2),Job(y1,[x,Wx,W@Wx],2))
    run(S,[j for v in J.values() for j in v]); say("reml")
    for i in ix:
        u,x,Wx=DR[i]; X=[x,Wx]; o={}; o["OLS"]=ols_t(u,X); o["FE"],o["FEc"]=block_fe(u,X,g); o["SDEM"],lh=sdem(u,X,W,lam); o["S+"]=sp(u,X); o["SCPC"]=scpc_t(sc,u,X,2); say(i,"scpc")
        o["GLS-SCPC"]=scpc_gls(sc,S,np.tile(LBM,(R,1)),u,X,1); j,jF,jP=J[i]; o["FGLS"]=(j.b[:,1],j.se[:,1],np.full(R,cr)); o["FGLS-SCPC"]=scpc_gls(sc,S,j.par,u,X,1); say(i,"gls-scpc")
        Z=[Li@np.ones((n,R))]+[Li@a for a in (u,x,Wx)]; C=np.stack(Z); M=np.einsum('anr,bnr->rab',C,C); A=M[:,[0,2,3]][:,:,[0,2,3]]; c=M[:,[0,2,3],1]; Ai=np.linalg.inv(A); b=np.einsum('rab,rb->ra',Ai,c); s2=(M[:,1,1]-(b*c).sum(1))/(n-3); o["GLS"]=(b[:,2],np.sqrt(s2*Ai[:,2,2]),np.full(R,cr))
        W2=W@Wx; y1=np.linalg.solve(np.eye(n)-.5*W,x+u); b2,V2=tsls_batch(u,W@u,[x],[Wx,W2]); ar=lambda y:(lambda r1,r2:(r2-r1)/2/(r1/(n-4)))(gls(y,[x,Wx,W2],Li)[1],gls(y,[x],Li)[1])
        lr0,r0=sarar_lr(u,[x],W,lam); lr1,r1=sarar_lr(u+x,[x],W,lam); say(i,"sarar")
        np.savez(f"../results/mc31_{m}_{PAIRS[i][0]}_{PAIRS[i][1]}.npz",lr0=lr0,lr1=lr1,r0=r0,r1=r1,t2sls=b2[:,0]/np.sqrt(V2[:,0,0]),AR=ar(u),ARp=ar(y1),FAR=jF.F,FARp=jP.F,par=j.par,**{k:np.array(v) for k,v in o.items()})
        print(f"{n}|{PAIRS[i]}|"+"|".join(f"{k} {100*rate(v):.1f}/{100*rate(v,.25):.1f}" for k,v in o.items()),flush=True)
