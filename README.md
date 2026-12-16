# Replication package

"Spurious Spillovers: What Spatial Lag Models Report When Regional Data Are Persistent"

The package contains the data and code needed to reproduce every table, figure and number in the paper and its Appendix S. It holds no results: `results/` and `tables/` are filled by the scripts.

## 1. Contents

| Folder | Content |
|---|---|
| `data/` | The two data sets of the paper (Section 3) |
| `code/` | Simulations, inference procedures and the country application (Python) |
| `vn/` | The application to Vietnamese communes (Python) |
| `build_vn_data/` | Scripts that rebuild `data/vn_*.csv` from the original sources (Python and R) |
| `results/`, `tables/` | Empty; written by the scripts |

## 2. Requirements

- Python 3.9 with numpy 2.0, scipy 1.13 and pandas 2.2 or later. matplotlib 3.9 is needed for the figures only.
- To rebuild the commune data only: R 4.4 with sf, terra and spdep, and Python with geopandas.

Random seeds are fixed in the scripts. Each script runs in one process, with one BLAS thread in `vn/`. Scripts print to standard output, so redirect the output to the file named below.

## 3. Data

### 3.1 Vietnamese communes (Section 7)

| File | Content |
|---|---|
| `data/vn_communes.csv` | One row per commune (11,163 rows). `GID_3`, `GID_2`, `GID_1`: GADM 4.1 identifiers of the commune, district and province. `rad2014`, `rad2024`: mean annual radiance of the VNP46A4 all-angle snow-free composite, averaged over the commune area. `area_km2`: commune area. `industrial_km2`: area of OpenStreetMap `landuse=industrial` in the commune. `motorway_km`: length of OpenStreetMap `highway=motorway` in the commune (both from the extract of 13 December 2026). Columns ending in `_240101` are from the extract of 1 January 2024 and are those used in the main specification: `industrial_km2_240101`, `industrial_large_km2_240101` (polygons of at least 50 ha), `motorway_km_240101`, `road_km_all_240101` (all mapped roads, assigned by segment midpoint). `motorway_open_km_2024`, `motorway_open_km_2014`: length of expressway sections opened for operation before 2024 and before 2014 according to official dates; `motorway_undated_km`: length without a matched date. `rad2014_int500`, `rad2024_int500`: radiance averaged over the part of the commune more than 500 m inside its boundary (missing if that part is empty), with its area `area_int500_km2`. `edge500`: 1 if the commune lies within 500 m of the national border or the coast. `junction_n_240101`: number of OpenStreetMap interchanges (`highway=motorway_junction`) in the commune; `junction_dist_km_240101`: distance in km from a point on the surface of the commune to the nearest interchange (extract of 1 January 2024). |
| `data/expressway_sections.csv` | 131 expressway sections: route, section, dates of technical opening and of opening for operation, type, and two source URLs (official or mainstream press, read on 13 December 2026). |
| `data/expressway_segments_dated.gpkg` | OpenStreetMap `highway=motorway` segments (extract of 13 December 2026, ODbL) with the opening date matched from `expressway_sections.csv`. |
| `data/vn_communes_coords_km.csv` | `x_km`, `y_km`: a point on the surface of each commune in UTM zone 48N, in km. `component`: connected component of the contiguity graph. The analysis uses the largest component, which has 11,115 communes. |
| `data/vn_queen_pairs.csv` | Queen contiguity pairs `(i, j)`. The indices are row numbers of `vn_communes.csv`, counted from 1. |

Sources:

- Commune boundaries: GADM version 4.1, level 3, with boundaries before July 2025 (https://gadm.org). The GADM license allows academic and other non-commercial use and does not allow redistribution without prior permission. For this reason the package contains no boundaries; it contains only values computed from them, keyed by GADM identifiers. To rebuild these values, download `gadm41_VNM.gpkg` from https://gadm.org/download_country.html.
- Night lights: NASA Black Marble VNP46A4, collection 2, tiles h28v06, h28v07 and h28v08 for 2014 and 2024. Citation: NASA VIIRS Land Science Investigator-led Processing System (2025), *VIIRS/NPP Lunar BRDF-Adjusted Nighttime Lights Yearly L3 Global 15 arc second Linear Lat Lon Grid*, NASA LAADS DAAC, https://doi.org/10.5067/VIIRS/VNP46A4.002. Download from https://ladsweb.modaps.eosdis.nasa.gov.
- Industrial land and expressways: OpenStreetMap, from the Geofabrik extract for Vietnam (https://download.geofabrik.de/asia/vietnam.html), files `vietnam-latest-free.gpkg.zip` downloaded on 13 December 2026 and the dated extract `vietnam-240101-free.shp.zip` (1 January 2024). Data © OpenStreetMap contributors, available under the Open Database License (ODbL 1.0, https://opendatacommons.org/licenses/odbl/1-0/). OpenStreetMap is edited continuously, so a later extract can give slightly different values. The deposited values are those used in the paper.

### 3.2 Countries (Section 7.6)

`data/ertur_koch_data91.txt` gives income, saving and population growth in 91 countries. It is the file `data91.txt` of the Journal of Applied Econometrics Data Archive, https://doi.org/10.15456/jae.2022319.0717374828 (license CC BY 4.0), for Ertur, C., and Koch, W. (2007), Growth, technological interdependence and spatial externalities: Theory and evidence, *Journal of Applied Econometrics* 22(6), 1033–1062. `data/ertur_koch_readme.txt` is the readme file of the archive.

### 3.3 Rebuilding the commune data

Put the downloaded files in `build_vn_data/raw/` (`gadm41_VNM.gpkg`, `vietnam-latest-free.gpkg`, and the six VNP46A4 files in `raw/VNP46A4/`), then run:

    cd build_vn_data
    mkdir -p data
    python3 0_osm_layers.py
    Rscript 1_commune_data.R
    Rscript 2_coordinates.R
    Rscript 3_dated_variables.R   # needs raw/vietnam-240101-free.shp.zip
    Rscript 4_interchanges.R

The scripts write the three `vn_*.csv` files to `build_vn_data/data/`, with the same columns as in `data/`.

## 4. Tables and figures of the paper

Run the scripts in `code/` from that folder and those in `vn/` from that folder. Files named `results/vn/...` are written by the `vn/` scripts themselves or should receive their redirected output. The numbers in Tables 5 to 7 are taken from the printed output of the `vn/` scripts.

| Table or figure | Commands |
|---|---|
| Table 1 | No computation |
| Table 2 | `mc23_noise.py 1000 > ../results/mc23_noise.txt` |
| Table 3 | `mc17_glsqml.py known > ../results/mc17_known.txt`; `mc20b_fqml_ps.py 16 1000 > ../results/mc20b_16.txt`; `mc20b_fqml_ps.py 32 1000 > ../results/mc20b_32.txt`; `mc20b_fqml_ps.py 48 500 > ../results/mc20b_48.txt` (FQML with the grid refined separately in each sample; `mc20_fqml.py` is the earlier version that pools the refinement) |
| Table 4 | `mc21_methods.py 32 1000` (writes `results/mc21_32_*.npz`); tests of ρ: `mc11_feasible.py rook 32 2000 > ../results/mc11_rook_32.txt` |
| Table 5, panels A and B | In `vn/`: `vn_a_conventional.py > ../results/vn/a.txt` (OLS, SLX, 2SLS, QML, GLS (LBM), AR sets); `vn_b_reml_point.py`; `vn_c_grid.py`; `vn_c2_boundary.py`; `vn_e_report.py > ../results/vn/e.txt` (FGLS, FAR, FQML); `vn_d_scpc.py > ../results/vn/d.txt` (SCPC row) |
| Table 5, panel C | Computed from `a.txt` and `e.txt` as described in the note to the table; the diagnostics with `code/spillcheck.py` (`kappa_diag`) |
| Table 6 | In `vn/`: `vn_r_robustness.py > ../results/vn/r.txt` and `vn_r2_bands.py > ../results/vn/r2.txt` (bands of 15, 25 and 30 km; Lévy–Brownian GLS at 20 km, quoted in Appendix S), after `vn_c_grid.py` (uses the selected variogram); panel C: `vn_j2_interchanges.py > ../results/vn/j2.txt` |
| Table 7 | `vn_e_report.py` (placebo part of `e.txt`), `vn_d_scpc.py` (FGLS–SCPC row) and `vn_i_power.py > ../results/vn/i.txt` (power rows), after `vn_b_reml_point.py`, `vn_c_grid.py` and `vn_c2_boundary.py` |
| Table 8 | No computation |

After the simulations have run, `python3 make_tables.py` (in `code/`) writes the LaTeX bodies of Tables 2–4 and of the simulation tables of Appendix S to `tables/`.

## 5. Tables and figures of Appendix S

| Table or figure | Commands (in `code/` unless stated otherwise) |
|---|---|
| Table S.1 | `kappa.py > ../results/kappa.txt` |
| Table S.2 | `mc8_fields.py > ../results/mc8_fields.txt`; `mc16_remedies.py kappa > ../results/mc16_kappa.txt` |
| Table S.3 | `mc1_slx_sar.py > ../results/mc1.txt` |
| Figure S.1 | `fig1.py` |
| Table S.4 | `mc5_rough.py > ../results/mc5_rough.txt` |
| Table S.5 | `mc27_bridge.py > ../results/mc27_bridge.txt` |
| Table S.6 | `mc18_vector_width.py iid > ../results/mc18_iid.txt` |
| Table S.7 | `mc18_vector_width.py vector > ../results/mc18_vector.txt` |
| Table S.8 | `mc15_confounded.py > ../results/mc15_confounded.txt` |
| Table S.9 | `mc18_vector_width.py width > ../results/mc18_width.txt` |
| Table S.10 | `mc12_range.py > ../results/mc12_range.txt`; `mc12b_corr.py > ../results/mc12b_corr.txt` |
| Table S.11 | `mc19_domain.py > ../results/mc19_domain.txt` |
| Table S.12 | No computation |
| Table S.13 | `mc7_true_effects.py > ../results/mc7_true.txt` |
| Table S.14 | `mc13_large.py > ../results/mc13_large.txt` |
| Table S.15 | `mc24_corr_sar.py 500 > ../results/mc24_corr.txt` |
| Table S.16 | `mc1_slx_sar.py > ../results/mc1.txt` |
| Table S.17 | `mc6_width.py > ../results/mc6_width.txt` |
| Table S.18 | `mc17_glsqml.py xlaw > ../results/mc17_xlaw.txt`, with the files of Table 3 |
| Table S.19 | `mc3_genuine.py > ../results/mc3_genuine.txt` |
| Table S.20 | `mc32_select.py 1000 > ../results/mc32_select.txt` |
| Table S.21 | `mc33_dispersed.py symbol 16,24,32,48,64,128,256,512,1024`; `mc33_dispersed.py exact 16,24,32,48,64`; `mc33_dispersed.py bound` (each writes its file in `results/`) |
| Table S.22 | `mc4_valid.py > ../results/mc4_valid.txt` |
| Table S.23 | `mc9_size.py > ../results/mc9_size.txt` |
| Figure S.2 | `fig2.py`, after `mc21_methods.py 32 1000` |
| Table S.24 | `mc11_feasible.py rook m R` and `mc11_feasible.py 6nn m R` for (m, R) = (16, 2000), (32, 2000), (48, 1000), each `> ../results/mc11_<site>_<m>.txt` |
| Table S.25 | `mc25_noise_power.py 16 1000 1000 > ../results/mc25_16.txt`; `mc25_noise_power.py 32 1000 500 > ../results/mc25_32.txt` |
| Table S.26 | `mc31_crosslaws.py 32 1000 > ../results/mc31_32.txt` (also writes `results/mc31_32_*.npz`) |
| Table S.27 | `mc30_grid.py 32 2000 coarse`, the same with `paper` and with `fine`, then `mc30_grid.py report 32 > ../results/mc30_32.txt` |
| Table S.28 | `mc26_measurement.py > ../results/mc26_measurement.txt` |
| Table S.29 | In `vn/`: `vn_j_fixed_law_checks.py > ../results/vn/j.txt` (after `vn_c_grid.py`) |
| Table S.30 | `mc34_smooth_confounder.py 32 500 > ../results/mc34_32.txt` |
| Table S.31 | In `vn/`: `vn_k_error_law.py` (writes `results/vn/error_law_profile.jsonl`), then `vn_k_table.py` (writes `results/vn/tab_error_law.tex`) |
| Table S.32 | In `vn/`: `VN_TEST=1 python3 vn_b_reml_point.py`, then `VN_TEST=1 python3 vn_f_offfamily.py > ../results/vn/f.txt` (862 communes around Hanoi) |
| Table S.33 | `app3_ek.py > ../results/app3_ek.txt` |

`khat_replay.py` recomputes the finite-sample ratio κ̂ on the draws of mc1, mc5, mc8, mc10 and mc12 and rewrites those cells in `results/`; run it after these scripts.

## 6. Numbers quoted in the text and not in a table

| Number | Command |
|---|---|
| Spatial I(1) tests (LFUR), Section 7.2 | `vn/vn_a_conventional.py` |
| Weak dependence tests (LFST), Section 7.2 | `vn/vn_a2_lfst.py > ../results/vn/a2.txt` |
| Likelihood of an autoregressive error, Section 7.5 and Appendix S | `vn/vn_h_sar_error.py > ../results/vn/h.txt` (after `vn_c_grid.py`) |
| Balance condition on the commune map, Appendix S | `vn/vn_g_balance.py > ../results/vn/g.txt` |
| Balance condition on lattices, Appendix S | `mc10_balance.py > ../results/mc10_balance.txt` |
| Constant φ_W, Section 4 | `constants_phi_tau.py > ../results/constants_phi_tau.txt` |
| Limit law of 2SLS without effects (check) | `mc2_limit_rho.py > ../results/mc2_limit_rho.txt` |
| QML criterion at the expected residual variance (check) | `mc16_remedies.py infill > ../results/mc16_infill.txt` |

## 7. Libraries

`lib.py`: fields, weights and OLS. `fgls.py`: feasible GLS. `fqml.py`: feasible QML. `methods.py`: competing procedures. `cscpc.py`: the C-SCPC test of Müller and Watson (2022, 2023), a Python port of their Matlab code (https://doi.org/10.5281/zenodo.11199509). `mc9_size_fn.py`: GLS statistics. `spillcheck.py`: `kappa_diag(x, W)` returns kappa-hat, S_xd/S_xx, S_dd/S_xx and the own weight for a regressor and a weight matrix (Box 1, step 2). `vn/vn_common.py`: data, weight matrix and distances for the commune application.

## 8. Running time

Most simulations run in minutes. The slow parts are the simulations with an estimated variogram (mc11, mc20, mc21, mc25, mc30, mc31) and the passes over the variogram grid on the commune map (`vn_c_grid.py`, `vn_c2_boundary.py`, `vn_d_scpc.py`). These take several hours each on one core. `vn_c_grid.py` and `vn_d_scpc.py` write checkpoints to `results/vn/` and resume when rerun.

## 9. Licenses

- Code: MIT License (`LICENSE`).
- `data/vn_*.csv`: Open Database License 1.0, because the files contain values derived from OpenStreetMap. Attribution: data © OpenStreetMap contributors; night lights from NASA Black Marble VNP46A4 (doi:10.5067/VIIRS/VNP46A4.002); commune identifiers and areas from GADM 4.1 (https://gadm.org).
- `data/ertur_koch_*`: CC BY 4.0, Journal of Applied Econometrics Data Archive.
