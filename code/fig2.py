"""Power curves for theta=0 from the stored estimates of mc21_methods.py (equivariance: adding delta*Wx to y shifts the estimate by delta)."""
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size":9,"font.family":"serif","axes.spines.top":False,"axes.spines.right":False})
M=(("FGLS","FGLS","#1f5fa8","-"),("FGLS-SCPC","FGLS–SCPC","#c4501b","--"),("S+","spatial+","#1b8a5a","-."),("SCPC","SCPC, OLS","#7a4bb0",(0,(1,1.2))))
T=(("LBM","(a) Lévy–Brownian"),("LTU","(b) Local to unity"),("noise","(c) LBM + noise"),("avg","(d) Locally averaged"),("H75","(e) Fractional, $H=0.75$"),("aniso","(f) Anisotropic")); d=np.linspace(0,.6,61)
fig,ax=plt.subplots(2,3,figsize=(6.5,4.3),sharex=True,sharey=True)
for a,(k,t) in zip(ax.ravel(),T):
    z=np.load(f"../results/mc21_32_{k}.npz")
    for m,l,c,s in M:
        if m=="SCPC" and k!="LTU": continue
        b,se,cv=z[m]; y=[50*np.mean(abs((b+e)/se)>cv)+50*np.mean(abs((b-e)/se)>cv) for e in d]; a.plot(d,y,color=c,ls=s,lw=1.6,label=l)
    a.axhline(5,color="0.5",lw=.7,ls=":"); a.set_title(t,fontsize=9); a.set_ylim(0,102); a.set_xlim(0,.6); a.grid(axis="y",color="0.92",lw=.6); a.set_axisbelow(True)
for a in ax[1]: a.set_xlabel(r"$\theta$")
for a in ax[:,0]: a.set_ylabel("Rejection rate (percent)")
h,l=ax[0,1].get_legend_handles_labels(); fig.legend(h,l,loc="lower center",ncol=4,frameon=False,fontsize=9); fig.tight_layout(rect=(0,.06,1,1)); fig.savefig("../tables/fig2.pdf"); fig.savefig("../tables/fig2.png",dpi=130)
