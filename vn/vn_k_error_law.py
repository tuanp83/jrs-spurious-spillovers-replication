"""Sensitivity to the error law: restricted likelihood profile over H in the family (eq:family) and two stationary
families, exponential (local to unity) and Matern 3/2, each with noise. SLX regressions of log light on (1,x,Wx).
One eigendecomposition per cell, noise profiled on a fine grid; each cell is appended to results/vn/error_law_profile.jsonl."""
from vn_common import *
import json, time
NF = np.r_[0, 10. ** np.arange(-3.5, 2.01, .125)]; F = os.path.join(OUT, "error_law_profile.jsonl")
done = {tuple(json.loads(l)["cell"]) for l in open(F)} if os.path.exists(F) else set()
cells = [("fbm", .005, .7), ("fbm", .005, .35), ("fbm", .01, .7), ("fbm", .025, .7), ("fbm", .025, .35), ("fbm", .05, .7), ("fbm", .1, .7), ("fbm", .2, .7), ("fbm", .3, 0.), ("fbm", .4, 0.), ("fbm", .5, 0.), ("fbm", .6, 0.), ("fbm", .75, 0.), ("fbm", .9, 0.), ("fbm", .2, 0.), ("fbm", .1, 0.)]
cells += [("exp", p, 0.) for p in (3., 10., 30., 100.)] + [("mat32", p, 0.) for p in (3., 10., 30.)]
D2m = D2(); y = Y["y1"]
for c in cells:
    if c in done: continue
    t0 = time.time(); fam, a, tau = c
    if fam == "fbm": K = D2m + tau ** 2; K **= a; K *= -.5
    else:
        K = np.sqrt(D2m) / a
        if fam == "exp": np.negative(K, out=K); np.exp(K, out=K)
        else: K *= np.sqrt(3); E = np.exp(-K); K += 1; K *= E; del E
    K -= K.mean(0); K -= K.mean(1, keepdims=True); w, V = np.linalg.eigh(K); del K
    k0 = np.abs(V.sum(0)).argmax(); w = np.maximum(np.delete(w, k0), 1e-12); V = np.delete(V, k0, 1); N = n - 1; rec = {"cell": list(c)}
    for xk, x in X.items():
        Z = V.T @ np.column_stack([y, x, W @ x]); q = 1 / (w[None] + NF[:, None]); M = np.einsum('gi,ia,ib->gab', q, Z, Z)
        A = M[:, 1:, 1:]; cc = M[:, 1:, 0]; b = np.linalg.solve(A, cc[..., None])[..., 0]; rss = M[:, 0, 0] - (b * cc).sum(1)
        l = .5 * np.log(q).sum(1) - .5 * np.linalg.slogdet(A)[1] - .5 * (N - 2) * np.log(rss); g = l.argmax(); se = np.sqrt(rss[g] / (N - 2) * np.diag(np.linalg.inv(A[g])))
        rec[xk] = dict(l=float(l[g]), noise=float(NF[g]), edge=bool(g in (0, len(NF) - 1)), b=b[g].tolist(), se=se.tolist())
    del V; open(F, "a").write(json.dumps(rec) + "\n"); print(c, f"{time.time()-t0:.0f}s", {k: round(rec[k]['l'], 2) for k in X}, flush=True)
print("done", flush=True)
