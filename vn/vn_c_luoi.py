"""One pass over the isotropic variogram grid: FGLS, FAR and FQML for the data and the placebo draws (R=200).
Checkpoint after each cell: results/vn/luoi_state.pkl; a rerun resumes."""
from vn_common import *
import pickle, json, time
from scipy.linalg import cholesky
from fgls import Job, HG, TG, NG
from fqml import GR, NF, ix
from lib import lbm_cov
R = 200; STATE = os.path.join(OUT, "luoi_state.pkl"); lam = lam_W(); LD = np.log(1 - GR[:, None] * np.sort(lam)).sum(1)
gA = np.round(np.arange(-.95, 1.2, .05), 2)
D2m = D2()
def make_jobs():
    J = {}
    for yk, y in Y.items():
        Wy = W @ y
        for xk, x in X.items():
            Wx = W @ x; W2 = W @ Wx
            J["fgls", yk, xk] = Job(y, [x, Wx]); J["far", yk, xk] = Job(y - Wy * gA, [np.repeat(a, len(gA), 1) for a in (x, Wx, W2)], drop=2)
            for m in ("SAR", "SDM"): J["fqml", yk, xk, m] = dict(Z=[y, Wy, x] + ([Wx] if m == "SDM" else []))
    law = json.load(open(os.path.join(OUT, "luat_uoc_luong.json"))); rng = np.random.default_rng(2024)
    S01 = (S_km - S_km.min(0)) / (S_km - S_km.min(0)).max(); Ll = cholesky(lbm_cov(S01 + .5) + 1e-12 * np.eye(n), lower=True)
    for xk, x in X.items():
        H, tau, nz = law[xk]["par"]; K = kern(D2m, H, tau); K[np.diag_indices(n)] += nz; Le = np.linalg.cholesky(K); del K
        for lw, L in (("EST", Le * law[xk]["sigma"]), ("LBM", Ll)):
            u = L @ rng.normal(size=(n, R)); xr = np.repeat(x, R, 1); Wx = W @ xr; W2 = W @ Wx; Wu = W @ u
            J["P", xk, lw, "u"] = u; J["P", xk, lw, "fgls"] = Job(u, [xr, Wx]); J["P", xk, lw, "far"] = Job(u, [xr, Wx, W2], drop=2)
            J["P", xk, lw, "fqml"] = dict(Z=[u, Wu, xr, Wx])
        del Le
    for j in J.values():
        if isinstance(j, dict) and "Z" in j:
            Rr = j["Z"][0].shape[1]; k = len(j["Z"]); j.update(l=np.full((len(GR), Rr), -np.inf), c=np.zeros((len(GR), Rr), int), best=np.full(Rr, -np.inf), b=np.zeros((Rr, k - 2)), r=np.zeros(Rr), par=np.zeros((Rr, 3)), coarse=None)
    return dict(J=J, done=[], par=[])
def fq_step(j, p, w, Vt, q, lq, ci):
    z = [Vt[id(v)] for v in j["Z"]]; K = len(z); Rr = z[0].shape[1]; M = np.zeros((len(NF), Rr, K, K))
    for a in range(K):
        for b in range(a, K): M[:, :, a, b] = M[:, :, b, a] = q @ (z[a] * z[b])
    A_ = M[:, :, 2:, 2:]; c = M[:, :, 2:, :2]; Bc = np.linalg.solve(A_, c); Q = M[:, :, :2, :2] - np.einsum('grka,grkb->grab', c, Bc); g0 = lq[:, None] - .5 * np.linalg.slogdet(A_)[1]
    lm = np.full((len(GR), Rr), -np.inf); ga = np.zeros((len(GR), Rr), int)
    for i, r in enumerate(GR): l = LD[i] + g0 - .5 * (n + 1 - K) * np.log(Q[:, :, 0, 0] - 2 * r * Q[:, :, 0, 1] + r * r * Q[:, :, 1, 1]); ga[i] = l.argmax(0); lm[i] = l[ga[i], np.arange(Rr)]
    up = lm > j["l"]; j["l"][up] = lm[up]; j["c"][up] = ci; t = lm.max(0); u = np.where(t > j["best"])[0]
    if len(u):
        k = lm[:, u].argmax(0); g = ga[k, u]; r = GR[k]; j["best"][u] = t[u]; j["r"][u] = r; j["b"][u] = Bc[g, u][:, :, 0] - r[:, None] * Bc[g, u][:, :, 1]; j["par"][u] = np.column_stack([np.tile(p, (len(u), 1)), NF[g]])
def cell(st, H, tau):
    t0 = time.time(); K = D2m + tau ** 2; K **= H; K *= -.5; K -= K.mean(0); K -= K.mean(1, keepdims=True)
    w, V = np.linalg.eigh(K); del K; k0 = np.abs(V.sum(0)).argmax(); w = np.maximum(np.delete(w, k0), 1e-12); V = np.delete(V, k0, 1)
    p = (1., 0., H, tau); st["par"].append((H, tau)); ci = len(st["par"]) - 1; Vt = {}
    for key, j in st["J"].items():
        if isinstance(j, np.ndarray): continue
        Zs = j.Z if isinstance(j, Job) else j["Z"]
        for a in Zs:
            if id(a) not in Vt: Vt[id(a)] = V.T @ a
    for key, j in st["J"].items():
        if isinstance(j, Job): j.step(p, w, V, cache=Vt)
    q = 1 / (w[None] + NF[:, None]); lq = .5 * np.log(q).sum(1)
    for key, j in st["J"].items():
        if isinstance(j, dict): fq_step(j, (H, tau), w, Vt, q, lq, ci)
    st["done"].append((H, tau)); print(f"cell H {H} tau {tau} {time.time()-t0:.0f}s", file=sys.stderr, flush=True)
def save(st):
    # Job and dict jobs reference arrays by id: rebuild ids on load is unsafe, so keep the whole state (arrays included) in one pickle
    pickle.dump(st, open(STATE + ".tmp", "wb"), protocol=4); os.replace(STATE + ".tmp", STATE)
if __name__ == "__main__":
    st = pickle.load(open(STATE, "rb")) if os.path.exists(STATE) else make_jobs()
    for H in HG:
        for tau in TG:
            if (H, tau) not in st["done"]: cell(st, H, tau); save(st)
    if "coarse_saved" not in st:
        for j in st["J"].values():
            if isinstance(j, dict): j["coarse"] = j["l"].copy(); j["bcoarse"] = j["best"].copy()
        st["coarse_saved"] = True; save(st)
    if "refine" not in st:
        C = {}
        for key, j in st["J"].items():
            if not isinstance(j, dict): continue
            cs = list(j["c"][j["l"].argmax(0), np.arange(j["l"].shape[1])]) + list(j["c"][ix(0.)])
            if key[0] == "fqml": C.update({c: 10 ** 9 for c in cs})
            else:
                for c in cs: C[c] = C.get(c, 0) + 1
        top = sorted(C, key=lambda c: -C[c])[:max(3, sum(v == 10 ** 9 for v in C.values()) + 3)]
        P = sorted({(round(st["par"][c][0] + e, 3), st["par"][c][1]) for c in top for e in (-.075, -.05, -.025, .025, .05, .075) if .01 < st["par"][c][0] + e < .99})
        st["refine"] = [p for p in P if p not in st["done"]]; save(st); print("refine", len(top), len(st["refine"]), file=sys.stderr, flush=True)
    for H, tau in st["refine"]:
        if (H, tau) not in st["done"]: cell(st, H, tau); save(st)
    print("done", file=sys.stderr, flush=True)
