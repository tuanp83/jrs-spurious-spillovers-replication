"""Per-sample refinement: each sample is refined only around its own first-pass maximizers, so no sample uses information from other samples.
Feasible QML of the SAR model and the SDM: variogram (A,H,tau,nu) and rho chosen jointly by (restricted) likelihood. First pass over the grid of fgls.py with a finer grid in nu
(8 points per power of ten); second pass, for every (A,H,tau) that is a maximizer in some sample at rho-hat or at a tested rho, over H +-.025, +-.05, +-.075 with the same A and tau."""
import sys,time
from fgls import *
GR=np.r_[np.arange(-.9,.99,.01),.99,.995]; NF=np.r_[0,10.**np.arange(-2.5,2.01,.125)]; ix=lambda v:np.abs(GR-v).argmin()
def cell(S,a,t,H,tau,B,h):
    Q=np.array([[np.cos(t),np.sin(t)],[-np.sin(t),np.cos(t)]]); D=dist((S/h)@Q.T*np.array([a,1.])/np.sqrt(a)); np.fill_diagonal(D,0); K=B.T@(-.5*(D**2+tau**2)**H)@B; w,V=np.linalg.eigh((K+K.T)/2); return np.maximum(w,1e-12),B@V
def fqml(S,J,lam,tests,AG=AG,HG=HG,TG=TG,refine=True,log=False):
    """J: dict of jobs with Z=[y,Wy,regressors...] (n,R). adds l (profile over GR), r, b, par, best"""
    n=len(S); B=basis(n); h=(np.prod(S.max(0)-S.min(0))/n)**(1/S.shape[1]); LD=np.log(1-GR[:,None]*np.sort(lam)).sum(1); par=[]
    for j in J.values(): R=j["Z"][0].shape[1]; k=len(j["Z"]); j.update(l=np.full((len(GR),R),-np.inf),c=np.zeros((len(GR),R),int),best=np.full(R,-np.inf),b=np.zeros((R,k-2)),r=np.zeros(R),par=np.zeros((R,5)))
    def step(p,mask=None):
        w,V=cell(S,*p,B,h); par.append(p); q=1/(w[None]+NF[:,None]); lq=.5*np.log(q).sum(1); cache={}
        for j in J.values():
            for z in j["Z"]:
                if id(z) not in cache: cache[id(z)]=V.T@z
            z=[cache[id(v)] for v in j["Z"]]; K=len(z); R=z[0].shape[1]; M=np.zeros((len(NF),R,K,K))
            for i in range(K):
                for k in range(i,K): M[:,:,i,k]=M[:,:,k,i]=q@(z[i]*z[k])
            A=M[:,:,2:,2:]; c=M[:,:,2:,:2]; Bc=np.linalg.solve(A,c); Q=M[:,:,:2,:2]-np.einsum('grka,grkb->grab',c,Bc); g0=lq[:,None]-.5*np.linalg.slogdet(A)[1]; lm=np.full((len(GR),R),-np.inf); ga=np.zeros((len(GR),R),int)
            for i,r in enumerate(GR): l=LD[i]+g0-.5*(n+1-K)*np.log(Q[:,:,0,0]-2*r*Q[:,:,0,1]+r*r*Q[:,:,1,1]); ga[i]=l.argmax(0); lm[i]=l[ga[i],np.arange(R)]
            if mask is not None: lm[:,~mask[id(j)]]=-np.inf
            up=lm>j["l"]; j["l"][up]=lm[up]; j["c"][up]=len(par)-1; t=lm.max(0); u=np.where(t>j["best"])[0]
            if len(u): k=lm[:,u].argmax(0); g=ga[k,u]; r=GR[k]; j["best"][u]=t[u]; j["r"][u]=r; j["b"][u]=Bc[g,u][:,:,0]-r[:,None]*Bc[g,u][:,:,1]; j["par"][u]=np.column_stack([np.tile(p,(len(u),1)),NF[g]])
    t0=time.time()
    for a,t in AG:
        for H in HG:
            for tau in TG: step((a,t,H,tau))
        if log: print("A",a,round(t,2),round(time.time()-t0),file=sys.stderr,flush=True)
    for j in J.values(): j["coarse"]=j["l"].copy(); j["bcoarse"]=j["best"].copy()
    if refine:
        own={}; P=set(); done=set(par)
        for j in J.values():
            R=j["l"].shape[1]; cs=[j["c"][j["l"].argmax(0),np.arange(R)]]+[j["c"][ix(v)] for v in (*tests,*([j["r0"]] if "r0" in j else []))]
            for r in range(R):
                pr={(par[c][0],par[c][1],round(par[c][2]+e,3),par[c][3]) for c in {cc[r] for cc in cs} for e in (-.075,-.05,-.025,.025,.05,.075) if .01<par[c][2]+e<.99}-done
                own[id(j),r]=pr; P|=pr
        P=sorted(P)
        if log: print("refine per sample",len(P),file=sys.stderr,flush=True)
        for p in P: step(p,{id(j):np.array([p in own[id(j),r] for r in range(j["l"].shape[1])]) for j in J.values()})
    if log: print("done",round(time.time()-t0),file=sys.stderr,flush=True)
    return J
def lr(j,v,k="l"): b=j["best"] if k=="l" else j["bcoarse"]; return 2*(b-j[k][ix(v)])
