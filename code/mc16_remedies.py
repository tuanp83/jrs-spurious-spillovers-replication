"""Three finite-sample refinements. (1) rho_n: maximizer of the QML criterion with the residual variance replaced by its expectation given the covariance C of the
outcome, on the county map (no simulation of y). (2) placebo with the own effect of homeownership/income set to its feasible GLS estimate, rho=theta=0.
(3) kappa_C: exact slope of thetahat on c given x when Cov(u)=C (ratio of quadratic forms), on the designs of mc8_fields.py with Levy-Brownian u."""
import sys
src=open('mc14_counties.py').read().split('if __name__')[0]; exec(src)
md=np.median; q=lambda a:np.percentile(a,[25,50,75]).round(3)
def rho_n(C,Xs,lam,W):
    """argmax (1/n) ln det(I-rW) - .5 ln E||M(I-rW)y||^2/n"""
    n=len(W); Q=np.linalg.qr(np.column_stack([np.ones(n)]+Xs))[0]; P=lambda A:A-Q@(Q.T@A); CW=C@W.T; tr=lambda A:np.trace(P(A)); a0,a1,a2=tr(C),tr(CW),tr(W@CW); r=np.r_[np.linspace(-.5,.99,2981),1-np.geomspace(.01,1e-5,400)[1:]]
    l=np.array([np.log(1-x*lam).mean() for x in r])-.5*np.log(a0-2*r*a1+r*r*a2); return r[l.argmax()]
part=sys.argv[1]
if part=="county":
    for nm,v in (("INC","log income"),("HOME","homeownership")):
        x=V[v]
        for k in (nm,"L"): C=cov(PAR[k]); print(f"rho_n {nm} error {k}: SAR {rho_n(C,[x],lam,W):.3f} SDM {rho_n(C,[x,W@x],lam,W):.3f}",flush=True)
    rng=np.random.default_rng(1616)
    for nm,v,b in (("INC","log income",-.010),("HOME","homeownership",.381)):
        x=V[v]; sg=fit(np.linalg.cholesky(cov(PAR[nm])),x); u=sg*np.linalg.cholesky(cov(PAR[nm]))@rng.normal(size=(n,R)); y1=b*x+u; X=np.repeat(x,R,1); WX=W@X; W2=W@WX; Wy=W@y1
        bb,_=tsls_batch(y1,Wy,[X],[WX,W2]); rs,be=qml(y1,Wy,[X],lam); rd,bd=qml(y1,Wy,[X,WX],lam); B,_=ols_batch(y1,[X,WX]); g0=(1/(1-rs[:,None]*lam)).mean(1); e0=(1/(1-rd[:,None]*lam)).mean(1); e1=(lam/(1-rd[:,None]*lam)).mean(1); r2={"INC":1.049,"HOME":.298}[nm]
        print(f"own effect {b}: {nm} 2SLS rho {q(bb[:,0])} 5-95 {np.percentile(bb[:,0],[5,95]).round(3)} share below data {np.mean(bb[:,0]<r2):.3f}; SAR rho {q(rs)} ADI {md(be[0]*g0):.3f} total {q(be[0]/(1-rs))}; SDM rho {q(rd)} b {q(bd[0])} theta {q(bd[1])} ADI {md(bd[0]*e0+bd[1]*e1):.3f}; SLX own {q(B[0])} nb {q(B[1])}",flush=True)
elif part=="kappa":
    import mc8_fields as M8
    print("design|n|median khat|median kappa_C neighbor|median kappa_C own|slope theta|slope b")
    def stat(x,u,W,lab,th):
        n,R=x.shape; C=M8.Cu; X=x-x.mean(0); d=W@x-x; d=d-d.mean(0); a=(X*d).sum(0); sx=(X*X).sum(0); Sp=(d*d).sum(0)-a*a/sx; k=-a/Sp; CX=C@X; kC=k+sx/Sp*(d*CX).sum(0)/(X*CX).sum(0); own=1-(1+a/sx)*kC; B,_=ols_batch(u,[x,W@x]); cu=(X*u).sum(0)/sx; sl=lambda z:(z@cu)/(cu@cu); print(f"{lab}|{n}|{md(k):.3f}|{md(kC):.3f}|{md(own):.3f}|{sl(B[1]):.3f}|{sl(B[0]):.3f}",flush=True)
    s8=open("mc8_fields.py").read().split('if __name__=="__main__":')[1]; import textwrap
    s8=textwrap.dedent(s8).replace("L=ch(lbm_cov(S));","L=ch(lbm_cov(S)); globals().__setitem__('Cu',lbm_cov(S));").replace("Lt=ch(lbm_cov(T));","Lt=ch(lbm_cov(T)); globals().__setitem__('Cu',lbm_cov(T));")
    M8.stat=stat; M8.rng=np.random.default_rng(808); M8.print=lambda *a,**k:None; exec(s8,M8.__dict__)
else:  # infill: rho_n as the map becomes denser with the estimated law held fixed in space (units of the county spacing)
    m0=56
    for m in (28,56,84,112):
        S2,_=grid(m,2); W2=W_lattice(m,2,"rook"); dg=W2.astype(bool).sum(1); sq=np.sqrt(dg); Ws=W2*sq[:,None]/sq[None]; ev=np.linalg.eigvalsh((Ws+Ws.T)/2); D2=dist(S2*m0)**2; np.fill_diagonal(D2,0)
        for lab,H,nz in (("H=.2, noise .316",.2,10**-.5),("H=.2, no noise",.2,0.),("LBM",.5,0.)):
            C=-.5*D2**H+2*D2.max()**H; C[np.diag_indices(len(C))]+=nz; print(f"infill m={m} n={m*m} {lab}: rho_n {rho_n(C,[],ev,W2):.3f}",flush=True)
