"""Power and minimum detectable spillover of FGLS-SCPC on the commune map, from the stored placebo draws (no new estimation).
Exact invariance: with y = theta*Wx + u and Wx among the regressors, every GLS residual equals that of u, so REML selects the same
variogram, the FGLS coefficient of Wx shifts by theta, and its standard error and SCPC critical value do not change
(checked by an injected theta in vn_j_fixed_law_checks.py). Run after vn_c_grid.py and vn_d_scpc.py."""
from vn_common import *
import pickle
from scipy import stats
from lib import ols_batch
sc = pickle.load(open(os.path.join(OUT, "scpc.pkl"), "rb")); st = pickle.load(open(os.path.join(OUT, "grid_state.pkl"), "rb")); J = st["J"]
ct = stats.t.ppf(.975, n - 3); TH = np.round(np.arange(0, .301, .005), 3)
sdy = np.log(d.rad2024.values + .5).std()
raw = {"x1": d.industrial_km2_240101.values / d.area_km2.values, "x2": (d.motorway_km_240101.values > 0) * 1.}
def pct(xk, th):   # percentage difference in radiance+0.5, as in Table 5, panel C
    x = X[xk][:, 0]; s = (W @ x).std() if xk == "x1" else 1 / raw[xk].std(); return 100 * (np.exp(th * sdy * s) - 1)
def mde(p): i = np.argmax(p >= .8); return TH[i] if p[-1] >= .8 else np.nan
for xk in X:
    b, se, cv = sc[("data", "y1", xk), 0]; lo, hi = b - cv * se, b + cv * se
    print(f"== {xk} data FGLS-SCPC theta {b:.3f} se {se:.3f} cv {cv:.2f} 95% CI [{lo:.3f}, {hi:.3f}] -> radiance% [{pct(xk, lo):.1f}, {pct(xk, hi):.1f}] point {pct(xk, b):.1f}")
    x = X[xk]; Wx = W @ x; B, t = ols_batch(Y["y1"], [x, Wx]); print(f"   SLX theta {B[1,0]:.3f} radiance% {pct(xk, B[1,0]):.1f}")
    for lw in ("EST", "LBM"):
        v = np.array([sc[("P", xk, lw), r] for r in range(500)]); g = J["P", xk, lw, "fgls"]; bt, st_ = g.b[:500, 1], g.se[:500, 1]
        u = J["P", xk, lw, "u"]; xr = np.repeat(x, u.shape[1], 1); Bo, to = ols_batch(u, [xr, W @ xr]); seo = Bo[1] / to[1]; cva = np.quantile(np.abs(to[1]), .95)
        assert np.allclose(v[:, 0], bt, atol=1e-6), "SCPC b khac FGLS b"
        pS = np.array([np.mean(np.abs(v[:, 0] + th) / v[:, 1] > v[:, 2]) for th in TH]); pT = np.array([np.mean(np.abs(bt + th) / st_ > ct) for th in TH])
        pO = np.array([np.mean(np.abs(Bo[1] + th) / seo > ct) for th in TH]); pOa = np.array([np.mean(np.abs(Bo[1] + th) / seo > cva) for th in TH])
        print(f"   {lw}: size SCPC {pS[0]:.3f} FGLS-t {pT[0]:.3f} OLS {pO[0]:.3f} (size-adj cv for OLS |t| {cva:.2f})")
        print(f"      MDE80 (std units) SCPC {mde(pS)} FGLS-t {mde(pT)} OLS size-adj {mde(pOa)} | radiance% SCPC {pct(xk, mde(pS)):.1f} FGLS-t {pct(xk, mde(pT)):.1f} OLS-adj {pct(xk, mde(pOa)):.1f}")
        for th in (.025, .05, .1, .15, .2):
            i = np.argmin(np.abs(TH - th)); print(f"      theta {th}: power SCPC {pS[i]:.3f} FGLS-t {pT[i]:.3f} OLS-adj {pOa[i]:.3f} (radiance% {pct(xk, th):.1f})")
        print(f"      median SCPC se {np.median(v[:,1]):.4f} median cv {np.median(v[:,2]):.2f} median FGLS se {np.median(st_):.4f} median OLS se {np.median(seo):.4f}")
print("coarse-grid (no pooled refinement) FQML LR rho=0 rejection: see vn_e_bao_cao 'rej coarse'")
