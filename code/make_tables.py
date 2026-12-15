import re,os
R="../results/"; P="../tables/"
nm={"nn1":r"$d=1$, two neighbors","k2":r"$d=1$, four neighbors","rook":r"$d=2$, rook","queen":r"$d=2$, queen","six":r"$d=3$, six neighbors"}
f=lambda s,k:re.search(re.escape(k)+r"\s*(-?[\d.]+)",s).group(1)
L=open(R+"mc1.txt").read().split("\n"); a=[];b=[];last=None
F=lambda n:f"{int(n):,}".replace(",","{,}")
for i in range(0,len(L)-2,3):
    s,t,q=L[i:i+3]; k=s.split()[0]; n=re.search(r"n=(\d+) kappa",s).group(1)
    lab=nm[k] if k!=last else ""
    if k!=last and last: a.append(r"\addlinespace"); b.append(r"\addlinespace")
    last=k
    sb=re.search(r" b=(-?[\d.]+) corr\(theta",s).group(1); rc=re.search(r"rej c=([\d.]+) b=([\d.]+) theta=([\d.]+)",s).groups()
    a.append(f"{lab} & {F(n)} & {f(s,'kappa=')} & {f(s,'-Sxd/Sdd=')} & {f(s,'slope theta=')} & {float(f(s,'kappa=')) and 1-float(f(s,'kappa=')):.3f} & {sb} & {rc[0]} & {rc[2]} & {rc[1]} \\\\".replace("-","$-$"))
    r2=re.search(r"q10/50/90=\[(.*?)\]",t).group(1).split(); rq=re.search(r"rho=\[(.*?)\]",q).group(1).split()
    b.append(f"{lab} & {F(n)} & {float(r2[1]):.3f} & {f(t,'IQR(rho)=')} & {f(t,'med|ATI-c|=')} & {f(t,'rej rho=')} & {float(rq[1]):.3f} & {f(q,'med|ATI-c|=')} & {f(q,'med|ADI|=')} & {f(t,'med|c|=')} \\\\")
open(P+"tab_slx.tex","w").write("\n".join(a)); open(P+"tab_sar.tex","w").write("\n".join(b))
o=[];last=None
for s in open(R+"mc3_genuine.txt"):
    k=s.split()[0]; n=re.search(r"n=(\d+)",s).group(1); lab=nm[k] if k!=last else ""
    if k!=last and last:o.append(r"\addlinespace")
    last=k; o.append(f"{lab} & {F(n)} & {f(s,'sd theta=')} & {f(s,'theory=')} & {f(s,'sd total=')} & {f(s,'sqrt(n)*sd=')} \\\\")
open(P+"tab_gen.tex","w").write("\n".join(o))
o=[];last=None
E={"LBM":"LBM","LTU c=5":"LTU, $c=5$","LTU c=20":"LTU, $c=20$","LBM+noise .05":"LBM + noise"}
for s in open(R+"mc4_valid.txt"):
    m=re.match(r"(\w+) n=(\d+) (.*?)\s+theta=0: OLS ([\d.]+) Conley ([\d.]+) GLS ([\d.]+) \| theta=.25: OLS [\d.]+ Conley [\d.]+ GLS ([\d.]+) .*2SLS-t ([\d.]+) AR\(0\) ([\d.]+) \| rho=.5: AR\(.5\) ([\d.]+) AR\(0\) ([\d.]+)",s)
    g=m.groups(); key=g[:2]; lab=("Rook lattice" if g[0]=="rook" else "Random sites, 6-NN")+f", $n={F(g[1])}$"
    if key!=last:
        if last:o.append(r"\addlinespace")
        o.append(r"\multicolumn{8}{l}{\emph{"+lab+r"}}\\")
    last=key; o.append(r"\quad "+E[g[2].strip()]+" & "+" & ".join(g[3:6])+f" & {g[6]} & {g[7]} & {g[8]} & {g[10]} \\\\")
open(P+"tab_val.tex","w").write("\n".join(o))
nm.update({"rad2":r"$d=2$, radius 2","rad3":r"$d=2$, radius 3","cube":r"$d=3$, 26 neighbors"})
o=[];last=None
def lab2(s):
    if s.startswith("frac"): return "Fractional, $H="+re.search(r"H=([\d.]+)",s).group(1)+"$"
    if s.startswith("LBM"): return r"LBM + noise, $\nu=0.5$"
    return r"Partial sums, AR(1), $\phi="+re.search(r"AR\(1\) (\S+)",s).group(1)+"$"
Q=sorted(open(R+"mc5_rough.txt"),key=lambda s:("rook" in s,s.startswith("partial"),lab2(s),int(re.search(r"n=(\d+) kappa",s).group(1))))
for s in Q:
    k="nn1" if "nn1" in s else "rook"; n=re.search(r"n=(\d+) kappa",s).group(1); key=lab2(s)+k; new=key!=last
    if new and last and last[-4:]!=key[-4:]: o.append(r"\addlinespace")
    last=key
    o.append(f"{lab2(s) if new else ''} & {nm[k] if new else ''} & {F(n)} & {f(s,'kappa=')} & {f(s,' ratio=')} & {f(s,'slope theta=')} & {re.search(r' b=(-?[0-9.]+) rej',s).group(1).replace('-','$-$')} \\\\")
open(P+"tab_rough.tex","w").write("\n".join(o))
o=[];last=None
for s in open(R+"mc6_width.txt"):
    k=s.split()[0]; n=re.search(r"n=(\d+)",s).group(1)
    if last and k!=last:o.append(r"\addlinespace")
    o.append(f"{nm[k] if k!=last else ''} & {F(n)} & {f(s,'kappa-1=')} & {f(s,'gn=')} & {f(s,'QML1-rho=')} & {f(s,'QMLbeta=')} & {f(s,'QMLati=')} & {f(s,'TSLSati=')} & {f(s,' c=')} \\\\"); last=k
open(P+"tab_width.tex","w").write("\n".join(o))
# ---- tables
NM={"LBM":"LBM, rook","LBM + noise, sd 0.05":"LBM + noise, s.d.\\ 0.05, rook","LBM + noise, sd 0.1":"LBM + noise, s.d.\\ 0.1, rook","LBM + noise, sd 0.2":"LBM + noise, s.d.\\ 0.2, rook","LBM, locally averaged":"LBM, locally averaged, rook","Fractional, H=0.75":"Fractional, $H=0.75$, rook","6-NN, uniform sites":"LBM, 6-NN, uniform sites","6-NN, clustered sites":"LBM, 6-NN, clustered sites"}
D={}
for l in open(R+"mc8_fields.txt").read().split("\n")[1:]:
    q=l.split("|")
    if len(q)==7: D.setdefault(q[0],[]).append(q[1:])
o=[]
KC={tuple(l.split("|")[:2]):l.split("|")[3] for l in open(R+"mc16_kappa.txt").read().split("\n")[1:] if l.count("|")>5}
for k in NM:
    if o:o.append(r"\addlinespace[2pt]")
    for i,q in enumerate(D[k]): q=q[:3]+[KC[k,q[0]]]+q[3:]; o.append(f"{NM[k] if i==0 else ''} & {F(q[0])} & "+" & ".join(q[1:]).replace("-","$-$")+r" \\")
open(P+"tab_fields.tex","w").write("\n".join(o))
Z={"rook":"$d=2$, rook","nn1":"$d=1$, two neighbors"}; o=[]; last=None
g=lambda v:"--" if v=="nan" else f"{float(v)+0.:.2f}".replace("-0.00","0.00").replace("-","$-$")
for l in open(R+"mc7_true.txt").read().split("\n")[1:]: 
    q=l.split("|")
    if len(q)<10: continue
    D.setdefault("T",[]).append(q)
for de in ("rook","nn1"):
    for tr in (("0","0","0"),("0","1","0"),("0","1","0.5"),("0.5","1","0")):
        if o:o.append(r"\addlinespace[2pt]")
        o.append(r"\multicolumn{13}{l}{\emph{"+Z[de]+f"; $\\rho={tr[0]}$, $b={tr[1]}$, $\\theta={tr[2]}$"+r"}}\\")
        for q in D["T"]:
            if q[0]==de and tuple(q[2:5])==tr:
                v=q[5:]; j=lambda a:", ".join(g(x) for x in a) if a[0]!="nan" else "--"
                o.append(f"{F(q[1])} & {j(v[0:3])} & {j(v[3:6])} & {g(v[6])} & {g(v[7])} & {g(v[9])} & {g(v[10])} & {g(v[11])} & {g(v[12])} & {g(v[13])} & {g(v[14])} & {g(v[15])} & {g(v[17])} \\\\")
open(P+"tab_true.tex","w").write("\n".join(o))
E2={"LBM":"LBM","LTU":"Local to unity","noise":"LBM + noise","avg":"LBM, locally averaged","H75":"Fractional, $H=0.75$","aniso":"LBM, anisotropic"}; S={}
for l in open(R+"mc9_size.txt").read().split("\n")[1:]:
    q=l.split("|")
    if len(q)==7: S[(q[0],q[1],q[2])]=q[3:]
o=[]
for n in ("256","1024","2304"):
    if o:o.append(r"\addlinespace")
    o.append(r"\multicolumn{9}{l}{\emph{$n="+F(n)+r"$}}\\")
    for k in E2: o.append(r"\quad "+E2[k]+" & "+" & ".join(S[("rook",n,k)]+S[("6nn",n,k)])+r" \\")
open(P+"tab_size.tex","w").write("\n".join(o))
CR={tuple(l.split('|')[:2]):l.split('|')[3] for l in open(R+'mc12b_corr.txt').read().split('\n')[1:] if l}
# ---- tables: range of dependence, feasible tests, larger lattice
o=[]; last=None
for l in sorted([l for l in open(R+"mc12_range.txt").read().split("\n")[1:] if l.count("|")>14],key=lambda l:(int(l.split("|")[0]),int(l.split("|")[1]))):
    q=l.split("|")
    if len(q)<16: continue
    if last and q[0]!=last: o.append(r"\addlinespace[2pt]")
    v=[CR[q[0],q[1]],q[6],q[5],q[13],q[8],q[15],q[10]]
    o.append(f"{q[0] if q[0]!=last else ''} & {F(q[1])} & "+" & ".join(f"{float(a):.2f}" for a in v).replace("-","$-$")+r" \\"); last=q[0]
open(P+"tab_range.tex","w").write("\n".join(o))
S={}
for site in ("rook","6nn"):
    for m in (16,32,48):
        for l in open(R+f"mc11_{site}_{m}.txt").read().split("\n")[1:]:
            q=l.split("|")
            if len(q)>=13: S[(site,str(m*m),q[2])]=[float(a) for a in q[3:13]]
o=[];pw=[]
pc=lambda v:" & ".join(f"{100*a:.1f}" for a in v)
for n in ("256","1024","2304"):
    if ("6nn",n,"aniso") not in S or ("rook",n,"aniso") not in S: print("missing n",n); continue
    if o:o.append(r"\addlinespace")
    o.append(r"\multicolumn{13}{l}{\emph{$n="+F(n)+r"$}}\\")
    for k in E2: o.append(r"\quad "+E2[k]+" & "+pc(S[("rook",n,k)][:6]+S[("6nn",n,k)][:6])+r" \\")
    if n=="2304": continue
    if pw:pw.append(r"\addlinespace")
    pw.append(r"\multicolumn{9}{l}{\emph{$n="+F(n)+r"$}}\\")
    for k in E2: pw.append(r"\quad "+E2[k]+" & "+pc(S[("rook",n,k)][6:]+S[("6nn",n,k)][6:])+r" \\")
open(P+"tab_size.tex","w").write("\n".join(o)); open(P+"tab_power.tex","w").write("\n".join(pw))
o=[];last=None
Q=[l.split("|") for l in open(R+"mc13_large.txt").read().split("\n")[1:] if l.count("|")>15]
for r0,b0 in (("0","0"),("0","1"),("0.5","1")):
    if o:o.append(r"\addlinespace[2pt]")
    o.append(r"\multicolumn{11}{l}{\emph{$\rho="+r0+"$, $b="+b0+r"$}}\\")
    for q in Q:
        if (q[1],q[2])==(r0,b0): o.append(F(q[0])+" & "+" & ".join(g(a) for a in (q[3],q[4],q[5],q[11],q[14],q[15],q[16],q[17],q[18],q[19]))+r" \\")
open(P+"tab_large.tex","w").write("\n".join(o))
L_={"rough":"$x=L_1+F$, $u=L_2+F$","prop":"$x=L_1$, $u=L_2+x$"}; o=[]; Q=[l.strip().split("|") for l in open(R+"mc15_confounded.txt").read().split("\n")[1:] if "|" in l]
for k in L_:
    if o:o.append(r"\addlinespace[2pt]")
    for i,q in enumerate([q for q in Q if q[0]==k]): w=[float(a) for a in q[2:]]; o.append(f"{L_[k] if i==0 else ''} & {F(q[1])} & {w[0]:.1f} & {n2(w[2])} & {n2(w[3])} & {n2(w[4])} & {n2(w[7])} & {p1(w[10])} & {p1(w[11])} & {p1(w[12])} \\\\")
open(P+"tab_conf.tex","w").write("\n".join(o))
# ---- tables
rd=lambda f:[l.strip().split("|") for l in open(R+f).read().split("\n")[1:] if "|" in l]
o=[f"{F(q[1])} & {n2(float(q[3]))} & {n2(float(q[4]))} & {n2(float(q[5]))} & {n2(float(q[6]))} & {float(q[7]):.3f} & {float(q[8]):.3f} & {n2(float(q[10]))} & {n2(float(q[9]))} \\\\" for q in rd("mc18_iid.txt")]; open(P+"tab_iid.tex","w").write("\n".join(o))
Q=rd("mc18_vector.txt"); v=lambda a:" & ".join(n2(float(x)) for x in a.split()); o=[r"$\bm\kappa_g$ && "+v(Q[0][1])+r" & & \\"]
for q in Q: o+= [r"\addlinespace[2pt]",f"Sample matrix & {F(q[0])} & {v(q[2])} & & \\\\",f"Slope across samples & & {v(q[3])} & {n2(float(q[6]))} & {n2(float(q[7]))} \\\\"]
open(P+"tab_vec.tex","w").write("\n".join(o))
o=[f"{q[0]} & {F(q[2])} & "+" & ".join(n2(float(x)) for x in (q[4],q[5],q[6],q[7],q[8],q[9],q[10],q[11]))+f" & {n2(float(q[12].split('/')[1]))} & {n2(float(q[13].split('/')[1]))} \\\\" for q in rd("mc18_width.txt")]; open(P+"tab_disc.tex","w").write("\n".join(o))
o=[]; pv=None
for q in rd("mc19_domain.txt"):
    if pv and q[0]!=pv: o.append(r"\addlinespace[2pt]")
    o.append(f"{q[0] if q[0]!=pv else ''} & {F(q[1])} & "+" & ".join(n2(float(x)) for x in (q[3],q[4],q[5],q[6],q[7],q[8],q[9],q[10],q[11]))+r" \\"); pv=q[0]
open(P+"tab_domain.tex","w").write("\n".join(o))
K={tuple(q[:6]):[float(x) for x in q[6:]] for q in rd("mc17_known.txt")+rd("mc17_xlaw.txt")}     # 0-2 usual rho,b,theta; 3 rho 4 disp 5 n^.5disp 6 b 7 disp 8 theta 9 disp 10 LR true 11 LR 0
import os
FQ={tuple(q[:6]):[float(x) for x in q[6:]] for f in ("mc20_16.txt","mc20_32.txt","mc20_48.txt") if os.path.exists(R+f) for q in rd(f)}   # key n,law,rho,b,theta,model; 0 rho 1 disp 2 b 3 disp 4 theta 5 disp 6 LR true 7 LR 0 8 H
na=lambda x:"--" if x!=x else n2(x); o=[]
for m_,dd in (("SAR",(("0.0","1.0","0.0"),("0.5","1.0","0.0"))),("SDM",(("0.0","1.0","0.0"),("0.0","1.0","0.5"),("0.5","1.0","0.0")))):
    if o:o.append(r"\addlinespace[2pt]")
    o.append(r"\multicolumn{13}{l}{\emph{"+m_+r"}}\\")
    for d_ in dd:
        for i,nn in enumerate(("256","1024","2304","4096")):
            k=K.get(("LBM",nn,*d_,m_)); g=FQ.get((nn,"LBM",*d_,m_))
            if k is None and g is None: continue
            o.append((("("+", ".join(x.replace(".0","") for x in d_)+")") if i==0 else "")+f" & {F(nn)} & "+(" & ".join((na(k[0]),na(k[1]),na(k[3]),na(k[4]),na(k[6]),na(k[8]),p1(k[10]))) if k else " & ".join(["--"]*7))+" & "+(" & ".join((na(g[0]),na(g[1]),na(g[4]),p1(g[6]))) if g else " & ".join(["--"]*4))+r" \\")
open(P+"tab_glsqml.tex","w").write("\n".join(o))
o=[r"\multicolumn{10}{l}{\emph{Known covariance, L\'evy--Brownian error}}\\"]
for x_,lab in (("H75","$x$ fractional, $H=0.75$"),("iid","$x$ i.i.d.")):
    for i,nn in enumerate(("256","1024","4096")): a=K[x_,nn,"0.5","1.0","0.0","SAR"]; b=K[x_,nn,"0.0","1.0","0.5","SDM"]; o.append(f"{lab if i==0 else ''} & {F(nn)} & {na(a[0])} & {na(a[3])} & {na(a[4])} & {p1(a[10])} & {na(b[0])} & {na(b[3])} & {na(b[8])} & {p1(b[10])} \\\\")
o+=[r"\addlinespace",r"\multicolumn{10}{l}{\emph{Estimated variogram}}\\"]
for x_,lab in (("noise","LBM + noise"),("H75","Fractional, $H=0.75$")):
    for i,nn in enumerate([z_ for z_ in ("256","1024","2304") if (z_,"noise","0.5","1.0","0.0","SAR") in FQ]): a=FQ[nn,x_,"0.5","1.0","0.0","SAR"]; b=FQ[nn,x_,"0.0","1.0","0.5","SDM"]; o.append(f"{lab if i==0 else ''} & {F(nn)} & -- & {na(a[0])} & {na(a[1])} & {p1(a[6])} & -- & {na(b[0])} & {na(b[4])} & {p1(b[6])} \\\\")
open(P+"tab_glsqml2.tex","w").write("\n".join(o))
# ---- local noise, competing procedures, correlated regressors, county methods, published SDM
o=[]; pv=None
for q in rd("mc23_noise.txt"):
    key=(q[0],q[2],q[3]); v=[float(x) for x in q[4:]]
    if pv and key!=pv: o.append(r"\addlinespace[2pt]")
    lab=(f"{q[0].capitalize()} & ({q[2]}, {q[3]})" if key!=pv else " &"); pv=key
    # 0 corr 1 r 2 own 3 lim 4 neigh 5 lim 6-7 slopes 8-10 2SLS 11-13 SAR 14-16 lim 17 dist 18 SDM 19 lim 20 dist 21-22 direct 23-24
    o.append(lab+f" & {F(q[1])} & "+" & ".join(n2(v[i]) for i in (0,2,3,4,5,9,12,15))+f" & {v[17]:.3f} & {n2(v[18])} & {n2(v[19])} & {v[20]:.3f} \\\\")
open(P+"tab_noise.tex","w").write("\n".join(o))
import numpy as np
LW=("LBM","LTU","noise","avg","H75","aniso"); Zm={k:np.load(R+f"mc21_32_{k}.npz") for k in LW}
def rt(k,m,e):
    b,s,c=Zm[k][m]; return f"{100*np.mean(abs((b+e)/s)>c):.1f}"
o=[r"\multicolumn{13}{l}{\emph{Tests of $\theta=0$}}\\"]
for m,lab,pw_ in (("OLS","OLS",0),("FE","OLS, block fixed effects",0),("FEc",r"\quad clustered by block",0),("SDEM","SDEM, ML",0),("S+","Spatial+",1),("SCPC","OLS, SCPC",0),("GLS","GLS",1),("FGLS","FGLS",1),("GLS-SCPC","GLS--SCPC",1),("FGLS-SCPC","FGLS--SCPC",1)):
    o.append(lab+" & "+" & ".join([rt(k,m,0) for k in LW]+([rt(k,m,.25) for k in LW] if pw_ else ["--"]*6))+r" \\")
o+=[r"\addlinespace[2pt]",r"\multicolumn{13}{l}{\emph{Tests of $\rho=0$}}\\"]; S32={k:S[("rook","1024",k)] for k in LW}
o.append("2SLS & "+" & ".join([f"{100*S32[k][3]:.1f}" for k in LW]+["--"]*6)+r" \\")
for b_ in ("0","1"): o.append(f"SARAR, LR, $b={b_}$ & "+" & ".join([f"{100*np.mean(Zm[k]['lr'+b_]>3.841):.1f}" for k in LW]+["--"]*6)+r" \\")
for lab,i,j in (("AR",4,8),("FAR",5,9)): o.append(lab+" & "+" & ".join([f"{100*S32[k][i]:.1f}" for k in LW]+[f"{100*S32[k][j]:.1f}" for k in LW])+r" \\")
open(P+"tab_comp.tex","w").write("\n".join(o))
o=[]; pv=None
for q in rd("mc24_corr.txt"):
    if q[0]!="rook": continue
    g_=(q[5],q[6]); v=[float(x) for x in q[7:]]
    if g_!=pv:
        if pv:o.append(r"\addlinespace[2pt]")
        o.append(r"\multicolumn{12}{l}{\emph{"+(r"$u=0.5x+L_2$" if g_[0]=="0.5" else r"$u=0.5\bar x+L_2$")+r"}}\\"); pv=g_
    j=lambda a:", ".join(n2(x) for x in a) if a[0]==a[0] else "--"; sg=lambda x:n2(x) if x==x else "--"
    o.append(f"({q[2]}, {q[3]}, {q[4]}) & {F(q[1])} & {j(v[0:3])} & {j(v[3:6])} & {sg(v[6])} & "+" & ".join(n2(v[i]) for i in (7,8,9,11,10,13,12))+r" \\")
open(P+"tab_corr.tex","w").write("\n".join(o))
E1=open(R+"app3_ek.txt").read().split("W2 SDM")[0]; fl=lambda s:[float(a) for a in re.findall(r"-?\d+\.?\d*",s)]; o=[]
m3=lambda x:f"{x:.3f}".replace("-","$-$")
a=fl(re.search(r"SDM ML: (.*)",E1).group(1).replace("LR0","")); o.append(f"SDM, ML & {m3(a[0])} & {m3(a[2])} & {m3(a[3])} & {m3(a[4])} & {m3(a[5])}\\\\")
def two(pat): m_=re.search(pat+r"[^\[]*\[([^\]]*)\]\s*\[([^\]]*)\]",E1); return fl(m_.group(1)),fl(m_.group(2))
for pat,lab in (("SLX OLS","SLX, OLS"),("LBM-GLS SLX/SDM","SLX, GLS"),("FGLS SLX/SDM","SLX, FGLS")): b,s_=two(pat); o.append(f"{lab} & -- & "+" & ".join(f"{n2(x)} ({y:.2f})" for x,y in zip(b,s_))+r"\\")
m_=re.search(r"FQML SLX/SDM rho (\S+) set \[(\S+?),(\S+?)\].*\[(.*?)\]",E1); b=fl(m_.group(4)); o.append(f"SDM, FQML & {n2(float(m_.group(1)))} [{n2(float(m_.group(2)))}, {n2(float(m_.group(3)))}] & "+" & ".join(n2(x) for x in b)+r"\\")
open(P+"tab_ek.tex","w").write("\n".join(o))

# ---- tables
n3=lambda v:f"{v:.3f}".replace("-","$-$")
o=[]; pv=None                                                                   # noise of any size (mc27)
for q in [l.split("|") for l in open(R+"mc27_bridge.txt").read().split("\n")[1:] if "|" in l]:
    v=[float(a) for a in q[1:]]; s_,S_,kh,ow,_,_,kg,_,k1,o1,kb,ob,ad=v
    if pv and q[0]!=pv:o.append(r"\addlinespace[2pt]")
    o.append(f"{F(q[0]) if q[0]!=pv else ''} & {s_:.2f} & "+" & ".join(n2(a) for a in (S_,kh,kg,k1,kb,ad,ow,o1,ob))+r" \\"); pv=q[0]
open(P+"tab_bridge.tex","w").write("\n".join(o))
o=[]                                                                            # strong noise (mc25)
for fn in ("mc25_16.txt","mc25_32.txt"):
    for i,q in enumerate([l.split("|") for l in open(R+fn).read().split("\n")[1:] if "|" in l]): o.append(" & ".join([F(q[0]) if i==0 else "",q[1],q[2],q[4],q[5],q[7],q[6],q[8],q[10],q[9],q[11],q[12]])+r" \\")
    if fn=="mc25_16.txt":o.append(r"\addlinespace[2pt]")
open(P+"tab_noisepower.tex","w").write("\n".join(o))
o=[]; Q=[l.split("|") for l in open(R+"mc26_measurement.txt").read().split("\n")[1:] if "|" in l]   # measurement error (mc26)
for a,b in zip(Q[::2],Q[1::2]):
    assert a[2]=="(1,0)" and b[2]=="(0,1)"
    if a[:2]==["queen","0.1"]:o.append(r"\addlinespace[2pt]")
    o.append(f"{a[0].capitalize() if a[1]=='0.1' else ''} & {a[1]} & "+" & ".join(n2(float(x)) for x in a[3:]+b[3:])+r" \\")
open(P+"tab_me.tex","w").write("\n".join(o))
# --- additional tables: profile in H (short), variogram selection, different laws of x and u, grid of the restricted likelihood, errors outside the family
import os
o=[]; pv=None
for l in open(R+"mc32_select.txt").read().split("\n"):
    q=l.split("|")
    if len(q)!=8 or q[0]=="n": continue
    if pv and q[1]!=pv: o.append(r"\addlinespace[2pt]")
    o.append((q[1] if q[1]!=pv else "")+f" & {F(q[0])} & "+" & ".join(f"{100*float(x):.1f}" for x in q[2:])+r" \\"); pv=q[1]
open(P+"tab_select.tex","w").write("\n".join(o))
# --- number of dispersed eigenvalues (mc33_dispersed.py): counts on the lattice for eps=.1, growth rates, bound 10^x at the largest m
Z={k:{} for k in ("exact","symbol")}
for k in Z:
    for l in open(R+f"mc33_{k}.txt"): q=[float(v) for v in l.split("|")]; Z[k].setdefault(tuple(q[:6]),{})[int(q[6])]=q[7:]
BD={tuple(float(v) for v in l.split('|')[:6]):float(l.split('|')[7]) for l in open(R+'mc33_bound64.txt') if l[0]!='H'}   # log10 of the bound at m=64, five decimals (mc33_dispersed.py bound)
import math; MS=(16,24,32,48,64); o=[]; gr=lambda z,a,b:math.log(z[b][0]/z[a][0])/math.log(b/a); pt={(0,0,1):lambda c:f"$\\lambda'={c[5]:.0f}$",(0,1,0):lambda c:f"$r'={c[4]:g}$",(1,0,0):lambda c:f"$H'={c[3]:g}$"}
for c in sorted(Z["exact"],key=lambda c:((c[5]!=c[2])+2*(c[3]!=c[0]),c[3],c[1])):
    z,y=Z["exact"][c],Z["symbol"][c]; d=tuple(int(c[j]!=c[j+3]) for j in range(3))
    o.append(f"$({c[0]:g},\\,{c[1]:g})$ & {pt[d](c)} & "+" & ".join(F(z[m][0]) for m in MS)+f" & {gr(z,32,64):.2f} & {gr(y,512,1024):.2f} & {2/(1+min(c[0],c[3])):.2f} & {(lambda b:f'{b:.3f}' if b>=.0005 else '$<$0.001')(10**BD[c])}"+r" \\"+("\n\\addlinespace[2pt]" if len(o) in (5,7) else ""))
open(P+"tab_disp.tex","w").write("\n".join(o))
XP=(("LBM","noise"),("noise","LBM"),("LTU","H75"),("H75","LTU"),("avg","aniso"),("aniso","avg"))
if all(os.path.exists(R+f"mc31_32_{a}_{b}.npz") for a,b in XP):
    Z={k:np.load(R+f"mc31_32_{k[0]}_{k[1]}.npz") for k in XP}; from scipy import stats as st_; cF=st_.f.ppf(.95,2,1020); rj=lambda z,m,e:f"{100*np.mean(abs((z[m][0]+e)/z[m][1])>z[m][2]):.1f}"; o=[r"\multicolumn{13}{l}{\emph{Tests of $\theta=0$}}\\"]
    for m,lab,pw_ in (("OLS","OLS",0),("FE","OLS, block fixed effects",0),("FEc",r"\quad clustered by block",0),("SDEM","SDEM, ML",0),("S+","Spatial+",1),("SCPC","OLS, SCPC",0),("GLS","GLS",1),("FGLS","FGLS",1),("GLS-SCPC","GLS--SCPC",1),("FGLS-SCPC","FGLS--SCPC",1)): o.append(lab+" & "+" & ".join([rj(Z[k],m,0) for k in XP]+([rj(Z[k],m,.25) for k in XP] if pw_ else ["--"]*6))+r" \\")
    pc=lambda a:f"{100*np.mean(a):.1f}"; o+=[r"\addlinespace[2pt]",r"\multicolumn{13}{l}{\emph{Tests of $\rho=0$}}\\","2SLS & "+" & ".join([pc(abs(Z[k]["t2sls"])>1.96) for k in XP]+["--"]*6)+r" \\"]
    for b_ in "01": o.append(f"SARAR, LR, $b={b_}$ & "+" & ".join([pc(Z[k]["lr"+b_]>3.841) for k in XP]+["--"]*6)+r" \\")
    for a in ("AR","FAR"): o.append(a+" & "+" & ".join([pc(Z[k][a]>cF) for k in XP]+[pc(Z[k][a+"p"]>cF) for k in XP])+r" \\")
    open(P+"tab_cross.tex","w").write("\n".join(o))
if os.path.exists(R+"mc30_32.txt"):
    G=[l.split("|") for l in open(R+"mc30_32.txt").read().split("\n") if l.startswith("1024|")]; o=[]
    for lab,key in (("All samples","all"),(r"$H<0.37$","H<.37"),(r"$0.37\le H<0.63$","H mid"),(r"$H\ge0.63$","H>.63"),(r"$\nu<0.3$","nu<.3"),(r"$\nu\ge0.3$","nu>=.3"),(r"$\lambda<2$","lam<2"),(r"$\lambda\ge2$","lam>=2")):
        g={q[1]:q for q in G if q[2]==key}; p=g["paper"]; f1=lambda x:f"{100*float(x):.1f}"
        o.append(lab+f" & {F(p[3])} & {f1(p[4])} & {f1(p[5])} & "+" & ".join(f1(g[k][6]) for k in ("coarse","paper","fine"))+f" & {f1(p[7])} & "+" & ".join(f1(g[k][8]) for k in ("coarse","paper","fine"))+" & "+" & ".join(f"{float(g[k][9]):.2f}" for k in ("coarse","paper","fine"))+r" \\")
    open(P+"tab_grid.tex","w").write("\n".join(o))
