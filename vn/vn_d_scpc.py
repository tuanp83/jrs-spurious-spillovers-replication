"""FGLS-SCPC for the data and the first 100 placebo draws at the estimated variogram of vn_c_luoi.py.
SCPC matrices are stored as float32; checkpoint results/vn/scpc.pkl."""
from vn_common import *
import pickle, time
from lib import dist
from cscpc import CSCPC, cbar, findcv
from scipy.special import gammaln
RS = 100; F = os.path.join(OUT, "scpc.pkl")
class CSCPC32(CSCPC):
    def __init__(s, D, rho=.03, al=.05, qmax=20):
        n_ = len(D); cb = cbar(rho, D); cm = cbar(1e-5, D); nc = max(2, int(np.ceil(np.log(cm / cb) / np.log(1.2)))); s.al = al; s.n = n_
        S0 = np.exp(-cb * D); S0 -= S0.mean(0); S0 -= S0.mean(1, keepdims=True); w, V = np.linalg.eigh((S0 + S0.T) / 2); del S0
        Wm = np.column_stack([np.ones(n_) / np.sqrt(n_), V[:, ::-1][:, :qmax]]); del V
        s.Sg = [np.exp(-cb * 1.2 ** i * D).astype(np.float32) for i in range(nc)]; Om = np.array([Wm.T @ (A @ Wm.astype(np.float32)).astype(float) for A in s.Sg])
        cv = np.array([findcv(Om, al, q) for q in range(1, qmax + 1)]); q = np.arange(1, qmax + 1); L = cv / np.sqrt(q) * np.exp(gammaln((q + 1) / 2) - gammaln(q / 2)); s.q = int(q[np.argmin(L)]); s.cv = cv[s.q - 1]; s.r = Wm[:, 1:s.q + 1]
        print("SCPC nc", nc, "q", s.q, "cv", round(s.cv, 3), file=sys.stderr, flush=True)
    def __call__(s, y, Xm, j):
        n_ = s.n; XX = np.linalg.inv(Xm.T @ Xm); b = XX @ Xm.T @ y; u = y - Xm @ b; e = n_ * (Xm * u[:, None]) @ XX[:, j]; e = e - e.mean(); sh = np.sqrt(((s.r.T @ e) ** 2).sum() / s.q); se = sh / np.sqrt(n_)
        x = Xm[:, j]; Z = np.delete(Xm, j, 1)
        if Z.shape[1]: x = x - Z @ np.linalg.lstsq(Z, x, rcond=None)[0]
        V = np.column_stack([x, Z]); t = x[:, None] * s.r; t = t - V @ np.linalg.lstsq(V, t, rcond=None)[0]; We = np.column_stack([np.abs(x) / np.sqrt(n_), np.where(x >= 0, 1., -1.)[:, None] * t])
        W32 = We.astype(np.float32); Om = np.array([We.T @ (A @ W32).astype(float) for A in s.Sg]); cv = max(s.cv, findcv(Om, s.al, s.q)); return b[j], se, cv
if __name__ == "__main__":
    st = pickle.load(open(os.path.join(OUT, "luoi_state.pkl"), "rb")); J = st["J"]; tasks = []
    for yk, y in Y.items():
        for xk, x in X.items(): j = J["fgls", yk, xk]; tasks.append((("data", yk, xk), j.par[:1], y, [x, W @ x]))
    for xk, x in X.items():
        for lw in ("EST", "LBM"):
            j = J["P", xk, lw, "fgls"]; u = J["P", xk, lw, "u"][:, :RS]; xr = np.repeat(x, RS, 1); tasks.append((("P", xk, lw), j.par[:RS], u, [xr, W @ xr]))
    del st, J
    o = pickle.load(open(F, "rb")) if os.path.exists(F) else {}
    S01 = (S_km - S_km.min(0)) / (S_km - S_km.min(0)).max(); Dm = dist(S01); np.fill_diagonal(Dm, 0); t0 = time.time(); sc = CSCPC32(Dm); del Dm
    print("SCPC setup", round(time.time() - t0), file=sys.stderr, flush=True)
    cells = sorted({(round(p[2], 3), round(p[3], 3)) for _, P, _, _ in tasks for p in P})
    print("cells", len(cells), cells, file=sys.stderr, flush=True)
    D2m = D2()
    for H, tau in cells:
        if ("cell", H, tau) in o: continue
        t0 = time.time(); K = D2m + tau ** 2; K **= H; K *= -.5; K -= K.mean(0); K -= K.mean(1, keepdims=True); w, V = np.linalg.eigh(K); del K
        k0 = np.abs(V.sum(0)).argmax(); w = np.maximum(np.delete(w, k0), 1e-12); V = np.delete(V, k0, 1)
        for key, P, yy, Xs in tasks:
            for r in np.where((np.round(P[:, 2], 3) == H) & (np.round(P[:, 3], 3) == tau))[0]:
                q = 1 / np.sqrt(w + P[r, 4]); f = lambda v: V @ (q * (V.T @ v))
                yy_ = yy[:, r] if yy.shape[1] > 1 else yy[:, 0]; Xm = np.column_stack([f(a[:, r] if a.shape[1] > 1 else a[:, 0]) for a in Xs])
                o[key, r] = sc(f(yy_), Xm, 1)
        o["cell", H, tau] = True; pickle.dump(o, open(F, "wb")); print("cell", H, tau, round(time.time() - t0), file=sys.stderr, flush=True)
    for key, P, _, _ in tasks:
        v = np.array([o[key, r] for r in range(len(P))]); rej = np.mean(np.abs(v[:, 0] / v[:, 1]) > v[:, 2])
        print(key, "FGLS-SCPC theta: b %.3f se %.3f cv %.2f" % tuple(v[0]) if key[0] == "data" else f"rejection rate {rej:.3f} (R={len(v)})", flush=True)
