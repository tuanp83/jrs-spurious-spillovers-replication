"""Independent LBM fields y, x. SLX-OLS, SAR-2SLS (instruments Wx,W2x), SAR-QML."""
import numpy as np,sys
from lib import *
rng=np.random.default_rng(20261210); R=2000
eye=lambda v:np.percentile(v,[10,50,90])
slope=lambda a,c:(a@c)/(c@c)
for d,name,ms in ((1,"nn1",(200,800,3200)),(1,"k2",(200,800,3200)),(2,"rook",(16,32,64)),(2,"queen",(16,32,64)),(3,"six",(8,12,16))):
    for m in ms:
        S,_=grid(m,d); n=m**d; W=W_lattice(m,d,name); L=cholesky(lbm_cov(S)+1e-12*np.eye(n),lower=True)
        Y=L@rng.normal(size=(n,R)); X=L@rng.normal(size=(n,R)); WX=W@X; WY=W@Y; W2X=W@WX
        c,tc=ols_batch(Y,[X]); B,t=ols_batch(Y,[X,WX]); c=c[0]
        Xd=X-X.mean(0); Dx=WX-X; sxd=(Xd*Dx).sum(0); rat=np.median(-sxd/(((Dx-Dx.mean(0))**2).sum(0)-sxd**2/(Xd**2).sum(0)))  # printed under the label -Sxd/Sdd
        b2,V2=tsls_batch(Y,WY,[X],[WX,W2X]); rho,beta=b2.T; ati=beta/(1-rho)
        g=np.stack([beta/(1-rho)**2,1/(1-rho)],1); tati=ati/np.sqrt(np.einsum('ra,rab,rb->r',g,V2,g))
        # QML
        dg=W.astype(bool).sum(1); sq=np.sqrt(dg); Ws=W*sq[:,None]/sq[None]; ev=np.linalg.eigvalsh((Ws+Ws.T)/2)
        pr=lambda V:(V-V.mean(0))-Xd*((Xd*(V-V.mean(0))).sum(0)/(Xd**2).sum(0))
        ey,ew=pr(Y),pr(WY); a0,a1,a2=(ey**2).sum(0),(ey*ew).sum(0),(ew**2).sum(0)
        dl=np.concatenate([np.exp(np.linspace(np.log(1e-7),np.log(.05),3000)),np.linspace(.05,1.95,2000)[1:]]); rg=1-dl
        ld=np.array([np.log(np.abs(1-r*ev)).mean() for r in rg])
        ll=ld[:,None]-.5*np.log(a0-2*rg[:,None]*a1+rg[:,None]**2*a2); rq=rg[ll.argmax(0)]
        bq=(Xd*(Y-rq*WY)).sum(0)/(Xd**2).sum(0); aq=bq/(1-rq); adi=np.array([bq[j]*np.mean(1/(1-rq[j]*ev)) for j in range(R)])
        print(f"{name} m={m} n={n} kappa={kappa(name):.3f} | -Sxd/Sdd={rat:.3f} slope theta={slope(B[1],c):.3f} b={slope(B[0],c):.3f} corr(theta,c)={np.corrcoef(B[1],c)[0,1]:.3f} corr(b,c)={np.corrcoef(B[0],c)[0,1]:.3f} | rej c={np.mean(abs(tc[0])>1.96):.3f} b={np.mean(abs(t[0])>1.96):.3f} theta={np.mean(abs(t[1])>1.96):.3f}")
        print(f"   2SLS rho q10/50/90={eye(rho).round(3)} sqrt(n)*IQR(rho)={np.sqrt(n)*np.subtract(*np.percentile(rho,[75,25])):.2f} med|ATI-c|={np.median(abs(ati-c)):.4f} med|beta|={np.median(abs(beta)):.4f} med|c|={np.median(abs(c)):.3f} rej rho={np.mean(abs(rho/np.sqrt(V2[:,0,0]))>1.96):.3f} rejATI={np.mean(abs(tati)>1.96):.3f}")
        print(f"   QML  rho={eye(rq).round(4)} med|ATI-c|={np.median(abs(aq-c)):.4f} med|beta|={np.median(abs(bq)):.4f} med|ADI|={np.median(abs(adi)):.4f} corr(ATI,c)={np.corrcoef(aq,c)[0,1]:.3f} at-bound={np.mean(rq>1-2e-7):.3f}",flush=True)
