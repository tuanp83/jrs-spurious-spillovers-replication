"""Report from results/vn/luoi_state.pkl: FGLS, FAR, FQML for the data (Table 5) and rejection rates of the placebo study (Table 6)."""
from vn_common import *
import pickle
from scipy import stats
from fqml import GR, lr
from fgls import NG, HG, TG
from lib import ols_batch
from mc7_true_effects import qml
st = pickle.load(open(os.path.join(OUT, "luoi_state.pkl"), "rb")); J = st["J"]; lam = np.sort(lam_W()); md = np.median
gA = np.round(np.arange(-.95, 1.2, .05), 2); cvF = stats.f.ppf(.95, 2, n - 4); ct = stats.t.ppf(.975, n - 3)
print("cells done", len(st["done"]), "refined", len(st.get("refine", [])))
for yk in Y:
    for xk in X:
        j = J["fgls", yk, xk]; b, se, par = j.b[0], j.se[0], j.par[0]
        edge = f"H {'EDGE' if par[2] in (min(h for h, t in st['done']), max(h for h, t in st['done'])) else 'in'} tau {'EDGE' if par[3] in (min(t for h, t in st['done']), max(t for h, t in st['done'])) else 'in'} noise {'EDGE' if par[4] in (NG[0], NG[-1]) else 'in'}"
        print(f"== {yk} {xk}: FGLS own {b[0]:.3f} ({se[0]:.3f}) neighbor {b[1]:.3f} ({se[1]:.3f}) | (a,t,H,tau,noise) {par.round(3)} [{edge}]")
        f = J["far", yk, xk].F; cs = gA[f < cvF]; print(f"   FAR 95% set: {(cs.min(), cs.max(), len(cs)) if len(cs) else 'empty'} of {len(gA)}; F(0) {f[np.abs(gA).argmin()]:.2f} cv {cvF:.2f}")
        for m in ("SAR", "SDM"):
            q = J["fqml", yk, xk, m]; r = q["r"][0]; bb = q["b"][0]; ci = GR[2 * (q["best"][0] - q["l"][:, 0]) < 3.841]; t0, t1 = (1 / (1 - r * lam)).mean(), (lam / (1 - r * lam)).mean()
            th = bb[1] if m == "SDM" else 0.; ad = bb[0] * t0 + th * t1; at = (bb[0] + th) / (1 - r)
            print(f"   FQML {m}: rho {r:.3f} LR set [{ci.min():.2f},{ci.max():.2f}] LR(0) {lr(q,0.)[0]:.2f} (coarse {lr(q,0.,'coarse')[0]:.2f}) b {bb[0]:.3f} theta {th:.3f} direct {ad:.3f} indirect {at-ad:.3f} total {at:.3f} par {q['par'][0].round(3)}")
print("\n== placebo (y=u, R=%d)" % J["P", "x1", "EST", "u"].shape[1])
print("design|corr(u,Wu) med|slope thetahat on cu|kappa hat|rej t OLS theta|rej FGLS theta|rej FGLS b|rej FAR rho=0|rej FQML LR rho=0|rej coarse|QML SDM rho q25 q50 q75|FQML rho q50|share |theta|>=obs|median H|median noise")
obs = {}
for xk, x in X.items():
    Wx = W @ x; B, _ = ols_batch(Y["y1"], [x, Wx]); obs[xk] = B[1, 0]
for xk, x in X.items():
    for lw in ("EST", "LBM"):
        u = J["P", xk, lw, "u"]; Rr = u.shape[1]; xr = np.repeat(x, Rr, 1); Wx = W @ xr; Wu = W @ u
        c_ = lambda a: a - a.mean(0); Xc = c_(xr); dd = c_(Wx - xr); sxx = (Xc * Xc).sum(0); sxd = (Xc * dd).sum(0); sdd = (dd * dd).sum(0); cu = (Xc * u).sum(0) / sxx; kh = (-sxd / (sdd - sxd ** 2 / sxx))[0]
        B, t = ols_batch(u, [xr, Wx]); sl = (B[1] @ cu) / (cu @ cu); rd, bd = qml(u, Wu, [xr, Wx], lam)
        g = J["P", xk, lw, "fgls"]; fa = J["P", xk, lw, "far"]; fq = J["P", xk, lw, "fqml"]
        cr = np.median([np.corrcoef(u[:, r], Wu[:, r])[0, 1] for r in range(Rr)])
        o = [cr, sl, kh, np.mean(abs(t[1]) > ct), np.mean(abs(g.b[:, 1] / g.se[:, 1]) > ct), np.mean(abs(g.b[:, 0] / g.se[:, 0]) > ct), np.mean(fa.F > cvF), np.mean(lr(fq, 0.) > 3.841), np.mean(lr(fq, 0., "coarse") > 3.841), *np.percentile(rd, [25, 50, 75]), md(fq["r"]), np.mean(abs(B[1]) >= abs(obs[xk])), md(g.par[:, 2]), md(g.par[:, 4])]
        print(f"{xk}-{lw}|" + "|".join(f"{v:.3f}" for v in o), flush=True)
