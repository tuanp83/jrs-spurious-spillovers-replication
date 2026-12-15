"""One-off check: Recompute the finite-sample allocation ratio kappa-hat = -Sxd/(Sdd-Sxd^2/Sxx) on the draws of mc1, mc5, mc8, mc10 and mc12 (same seeds and call order).
The earlier ratio -Sxd/Sdd is recomputed too and compared with the stored output, which verifies that the draws are identical. Rewrites only the kappa-hat cells."""
import re,sys
from lib import *
import mc8_fields as M8
O="../results/"; bad=0
def two(x,W): X=x-x.mean(0); d=W@x-x; d=d-d.mean(0); a=(X*d).sum(0); b=(d*d).sum(0); c=(X*X).sum(0); return -a/b,-a/(b-a*a/c)
def chk(lab,old,k):
    global bad; ok=abs(old-k)<.0051; bad+=not ok; print(("ok  " if ok else "DIFF"),lab,old,round(float(k),3),flush=True)
# mc1
rng=np.random.default_rng(20261210); R=2000; T=open(O+"mc1.txt").read().split("\n"); i=0
for d,name,ms in ((1,"nn1",(200,800,3200)),(1,"k2",(200,800,3200)),(2,"rook",(16,32,64)),(2,"queen",(16,32,64)),(3,"six",(8,12,16))):
    for m in ms:
        S,_=grid(m,d); n=m**d; W=W_lattice(m,d,name); L=cholesky(lbm_cov(S)+1e-12*np.eye(n),lower=True); rng.normal(size=(n,R)); x=L@rng.normal(size=(n,R)); a,b=two(x,W)
        old=float(re.search(r"-Sxd/Sdd=(\S+)",T[i]).group(1)); chk(f"mc1 {name} {n}",old,np.median(a)); T[i]=re.sub(r"-Sxd/Sdd=\S+",f"-Sxd/Sdd={np.median(b):.3f}",T[i]); i+=3
t1="\n".join(T)
# mc5
rng=np.random.default_rng(5); T=open(O+"mc5_rough.txt").read().split("\n"); i=0
def go(L,W,extra=None):
    global i
    n=len(W); rng.normal(size=(n,R)); x=L@rng.normal(size=(n,R))
    if extra: x=x+extra*rng.normal(size=(n,R)); rng.normal(size=(n,R))
    a,b=two(x,W); chk("mc5 "+T[i][:40],float(re.search(r" ratio=(\S+)",T[i]).group(1)),np.median(a)); T[i]=re.sub(r" ratio=\S+",f" ratio={np.median(b):.3f}",T[i]); i+=1
for d,name,m in ((1,"nn1",200),(1,"nn1",3200),(2,"rook",16),(2,"rook",64)):
    S,_=grid(m,d); n=m**d; D=dist(S); np.fill_diagonal(D,0); r=np.sqrt((S**2).sum(1)); W=W_lattice(m,d,name)
    for H in (.25,.75): go(cholesky(.5*(r[:,None]**(2*H)+r[None]**(2*H)-D**(2*H))+1e-12*np.eye(n),lower=True),W)
    go(cholesky(lbm_cov(S)+1e-12*np.eye(n),lower=True),W,np.sqrt(.5/m))
for n in (200,3200):
    for ph in (-.5,.5): E=ph**abs(np.subtract.outer(np.arange(n),np.arange(n)))/(1-ph**2); go(np.cumsum(cholesky(E,lower=True),0)/np.sqrt(n),W_lattice(n,1,"nn1"))
t5="\n".join(T)
# mc8
new={}
def stat(x,u,W,lab,th): a,b=two(x,W); new[lab,len(x)]=(np.median(a),np.median(b))
M8.stat=stat; src=open("mc8_fields.py").read(); body=src.split('if __name__=="__main__":')[1]; M8.rng=np.random.default_rng(808); M8.print=lambda *a,**k:None
import textwrap; exec(textwrap.dedent(body),M8.__dict__)
T=open(O+"mc8_fields.txt").read().split("\n")
for j,l in enumerate(T):
    q=l.split("|")
    if len(q)==7 and q[1].isdigit(): a,b=new[q[0],int(q[1])]; chk("mc8 "+q[0]+q[1],float(q[3]),a); q[3]=f"{b:.3f}"; T[j]="|".join(q)
t8="\n".join(T)
# mc10
rng=np.random.default_rng(1010); R=1000; T=open(O+"mc10_balance.txt").read().split("\n"); i=0
for m in (16,32,64):
    n=m*m
    for lab in ("6nn uniform","6nn clustered","rook","upstream"):
        S=grid(m,2)[0] if lab in("rook","upstream") else (rng.uniform(size=(n,2)) if "uni" in lab else rng.beta(2,4,size=(n,2)))
        if lab=="rook": W=W_lattice(m,2,"rook")
        elif lab=="upstream": J=grid(m,2)[1]; W=np.zeros((n,n)); a=J[:,0]>0; W[np.where(a)[0],(J[a]-[1,0])@[m,1]]=1; W[~a,np.where(~a)[0]+m]=1
        else: W=W_knn(S,6)
        L=cholesky(lbm_cov(S)+1e-11*np.eye(n),lower=True); x=L@rng.normal(size=(n,R)); rng.normal(size=(n,R)); a,b=two(x,W); chk("mc10 "+lab+str(n),float(re.search(r"\[(.*)\]",T[i]).group(1).split()[1]),np.median(a)); T[i]=re.sub(r"\[.*\]",str(np.percentile(b,[10,50,90]).round(3)),T[i]); i+=1
t10="\n".join(T)
# mc12
rng=np.random.default_rng(1212); T=open(O+"mc12_range.txt").read().split("\n"); i=1
for m in (16,32,64):
    S,_=grid(m,2); n=m*m; W=W_lattice(m,2,"rook"); D=dist(S); np.fill_diagonal(D,0)
    for c in (1,5,20,100): L=cholesky(np.exp(-c*D)/(2*c)+1e-12*np.eye(n),lower=True); x=L@rng.normal(size=(n,R)); rng.normal(size=(n,R)); a,b=two(x,W); q=T[i].split("|"); chk(f"mc12 {c} {n}",float(q[6]),np.median(a)); q[6]=f"{np.median(b):.3f}"; T[i]="|".join(q); i+=1
t12="\n".join(T)
print("mismatches",bad)
if bad==0 and "write" in sys.argv:
    for f,t in (("mc1",t1),("mc5_rough",t5),("mc8_fields",t8),("mc10_balance",t10),("mc12_range",t12)): open(O+f+".txt","w").write(t)
    print("written")
