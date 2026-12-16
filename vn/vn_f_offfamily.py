"""Placebo regressions with errors outside the variogram family on 862 communes around Hanoi (run with VN_TEST=1; Table S, commune data).
FGLS, FAR and FGLS-SCPC over the isotropic grid, as in vn_c_grid.py."""
from vn_common import *
import pickle, json, time
from scipy import stats
from scipy.linalg import cholesky
from fgls import Job, HG, TG
from lib import lbm_cov, dist, ols_batch
assert TEST, "chay voi VN_TEST=1"
R = 500; RS = 200; LAWS = ("avg", "exp", "sar", "scale", "heavy", "nest"); F = os.path.join(OUT, "offfamily.pkl")
D2m = D2(); Dh = np.sqrt(D2m); S01 = (S_km - S_km.min(0)) / (S_km - S_km.min(0)).max(); D01 = dist(S01); np.fill_diagonal(D01, 0)
def draws():
    rng = np.random.default_rng(2929); z = lambda: rng.normal(size=(n, R)); ch = lambda K: cholesky(K + 1e-10 * np.eye(n), lower=True)
    Lb = ch(lbm_cov(S01 + .5)); Ex = ch(np.exp(-D01 / .1)); Ne = ch(2 * np.exp(-Dh / 4))
    law = json.load(open(os.path.join(OUT, "estimated_law.json")))["x1"]; H, tau, nz = law["par"]; Fi = ch(kern(D2m, H, tau)); s_nz = nz ** .5
    Wd = W.toarray(); A1 = (np.eye(n) + np.diag(deg) @ Wd) / (1 + deg)[:, None]; Gi = np.linalg.inv(np.eye(n) - .95 * Wd)
    sc = np.exp(np.log(4) * (S01[:, :1] / S01[:, 0].max() - .5))
    dr = {"avg": lambda: A1 @ (Lb @ z()), "exp": lambda: Ex @ z() + .5 * z(), "sar": lambda: Gi @ z(),
          "scale": lambda: sc * (Fi @ z() + s_nz * z()), "heavy": lambda: Fi @ z() + s_nz * rng.standard_t(3, size=(n, R)) / 3 ** .5,
          "nest": lambda: Lb @ z() + Ne @ z()}
    return {k: (dr[k](), dr[k]()) for k in LAWS}
def regs(x0):
    return {"x1": np.repeat(X["x1"], R, 1), "x2": np.repeat(X["x2"], R, 1), "same": x0}
if __name__ == "__main__":
    dd = draws(); J = {}
    for lw, (u, x0) in dd.items():
        for rg, x in regs(x0).items():
            Wx = W @ x; J[lw, rg, "fgls"] = Job(u, [x, Wx]); J[lw, rg, "far"] = Job(u, [x, Wx, W @ Wx], drop=2)
    for H in HG:
        for tau in TG:
            t0 = time.time(); K = D2m + tau ** 2; K **= H; K *= -.5; K -= K.mean(0); K -= K.mean(1, keepdims=True)
            w, V = np.linalg.eigh(K); k0 = np.abs(V.sum(0)).argmax(); w = np.maximum(np.delete(w, k0), 1e-12); V = np.delete(V, k0, 1); cache = {}
            for j in J.values(): j.step((1., 0., H, tau), w, V, cache)
            print("cell", H, tau, round(time.time() - t0), file=sys.stderr, flush=True)
    pickle.dump({k: (j.b, j.se, j.F, j.par) for k, j in J.items()}, open(F, "wb"))
    # FGLS-SCPC for the first RS draws, at the estimated parameters of each draw
    from vn_d_scpc import CSCPC32
    sc = CSCPC32(D01); cells = {}
    for lw, (u, x0) in dd.items():
        for rg, x in regs(x0).items():
            P = J[lw, rg, "fgls"].par[:RS]
            for r in range(RS): cells.setdefault((round(P[r, 2], 3), round(P[r, 3], 3)), []).append((lw, rg, r, P[r, 4]))
    o = {}
    for (H, tau), L in cells.items():
        K = D2m + tau ** 2; K **= H; K *= -.5; K -= K.mean(0); K -= K.mean(1, keepdims=True); w, V = np.linalg.eigh(K)
        k0 = np.abs(V.sum(0)).argmax(); w = np.maximum(np.delete(w, k0), 1e-12); V = np.delete(V, k0, 1)
        for lw, rg, r, nz in L:
            u, x0 = dd[lw]; x = regs(x0)[rg][:, r]; q = 1 / np.sqrt(w + nz); f = lambda v: V @ (q * (V.T @ v))
            o[lw, rg, r] = sc(f(u[:, r]), np.column_stack([f(x), f(W @ x)]), 1)
    ct = stats.t.ppf(.975, n - 3); cF = stats.f.ppf(.95, 2, n - 4); md = np.median
    print(f"n {n}; R {R}; SCPC R {RS}")
    print("law|x|rej OLS t theta|rej FGLS theta|rej FGLS b|rej FAR rho=0|rej FGLS-SCPC theta|sd theta OLS|sd theta FGLS|mean se FGLS|median H|median tau|median noise")
    for lw, (u, x0) in dd.items():
        for rg, x in regs(x0).items():
            B, t = ols_batch(u, [x, W @ x]); j = J[lw, rg, "fgls"]; fa = J[lw, rg, "far"]
            s = np.array([o[lw, rg, r] for r in range(RS)]); rs = np.mean(np.abs(s[:, 0] / s[:, 1]) > s[:, 2])
            v = (np.mean(abs(t[1]) > 1.96), np.mean(abs(j.b[:, 1] / j.se[:, 1]) > ct), np.mean(abs(j.b[:, 0] / j.se[:, 0]) > ct), np.mean(fa.F > cF), rs,
                 B[1].std(), j.b[:, 1].std(), j.se[:, 1].mean(), md(j.par[:, 2]), md(j.par[:, 3]), md(j.par[:, 4]))
            print(f"{lw}|{rg}|" + "|".join(f"{a:.3f}" for a in v), flush=True)
