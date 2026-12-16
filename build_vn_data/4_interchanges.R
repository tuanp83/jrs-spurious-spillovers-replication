# Expressway interchanges (OpenStreetMap nodes highway=motorway_junction) in the Geofabrik extract of 1 January 2024:
# number of interchanges in each commune and distance (km) from a point on the surface of the commune to the nearest interchange.
# Inputs: raw/gadm41_VNM.gpkg, raw/vietnam-240101-free.shp.zip (see 3_dated_variables.R). Output: columns appended to data/vn_communes.csv.
suppressMessages({library(sf)}); sf_use_s2(FALSE)
Z24 <- paste0("/vsizip/", normalizePath("raw/vietnam-240101-free.shp.zip"))
xa <- st_transform(st_make_valid(st_read("raw/gadm41_VNM.gpkg", layer = "ADM_ADM_3", quiet = TRUE)[, "GID_3"]), 32648)
t <- st_read(file.path(Z24, "gis_osm_traffic_free_1.shp"), quiet = TRUE); j <- st_transform(t[t$fclass == "motorway_junction", ], 32648)
k <- lengths(st_intersects(xa, j)); pt <- suppressWarnings(st_point_on_surface(st_geometry(xa)))
out <- data.frame(GID_3 = xa$GID_3, junction_n_240101 = k, junction_dist_km_240101 = apply(st_distance(pt, j), 1, min) / 1000)
d <- read.csv("data/vn_communes.csv"); d <- d[, setdiff(names(d), names(out)[-1])]
i <- match(d$GID_3, out$GID_3); stopifnot(!anyNA(i)); d <- cbind(d, out[i, -1])
write.csv(d, "data/vn_communes.csv", row.names = FALSE)
