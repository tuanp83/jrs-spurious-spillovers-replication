"""Further checks of scale: W as distance bands of 15, 25 and 30 km (FGLS and FGLS-SCPC at the variogram held fixed, as in vn_r_robustness.py)
and GLS with a Levy-Brownian error for the 20 km band. One process, one BLAS thread."""
from vn_r_robustness import *
if __name__ == "__main__":
    t0 = time.time(); allk = np.ones(n, bool); f = eig(allk); sc = scpc(allk); print("setup", round(time.time() - t0), file=sys.stderr, flush=True)
    y1 = Y["y1"][:, 0]; x1 = X["x1"][:, 0]; x2 = X["x2"][:, 0]
    from scipy.spatial import cKDTree
    T = cKDTree(S_km); Wb = {}
    for bk in (15, 20, 25, 30):
        P = T.query_pairs(bk, output_type="ndarray"); B = sp.csr_matrix((np.ones(2 * len(P)), (np.r_[P[:, 0], P[:, 1]], np.r_[P[:, 1], P[:, 0]])), shape=(n, n))
        dg = np.asarray(B.sum(1)).ravel(); z0 = dg == 0
        if z0.any():
            _, nn = T.query(S_km[z0], k=2); B = B + sp.csr_matrix((np.ones(z0.sum()), (np.where(z0)[0], nn[:, 1])), shape=(n, n)); dg = np.asarray(B.sum(1)).ravel()
        Wb[bk] = sp.diags(1 / dg) @ B; print(f"band {bk} km: mean neighbors {dg.mean():.1f}, without neighbor in band {z0.sum()}", flush=True)
        if bk != 20: run(f"x1 band {bk} km", y1, x1, Wb[bk], f, sc); run(f"x2 band {bk} km", y1, x2, Wb[bk], f, sc)
    del f
    law["x1"]["par"] = (0.5, 0.0, 0.0); fl = eig(allk)
    for xk, x in (("x1", x1), ("x2", x2)):
        for bk in (1, 20):
            Wm = W if bk == 1 else Wb[bk]; lab = "contiguity" if bk == 1 else f"band {bk} km"
            Xg = np.column_stack([fl(a) for a in (x, Wm @ x)]); yg = fl(y1); G = np.linalg.inv(Xg.T @ Xg); bg = G @ Xg.T @ yg; eg = yg - Xg @ bg
            sg = np.sqrt(eg @ eg / (n - 3) * np.diag(G)); print(f"LBM-GLS {xk} {lab}: own {bg[0]:.3f} ({sg[0]:.3f}) nb {bg[1]:.3f} ({sg[1]:.3f}) t {bg[1]/sg[1]:.2f}", flush=True)
    print("done", round(time.time() - t0), file=sys.stderr, flush=True)
