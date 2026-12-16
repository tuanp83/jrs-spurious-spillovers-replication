# Additional commune variables: OpenStreetMap as of 1 January 2024, expressways by official opening date,
# light in the interior of each commune (500 m inward buffer) and communes at the national border or coast.
# Inputs (not redistributed; see README):
#   raw/gadm41_VNM.gpkg                     GADM 4.1 (layers ADM_ADM_3 and ADM_ADM_0)
#   raw/vietnam-240101-free.shp.zip         Geofabrik extract of 1 January 2024, https://download.geofabrik.de/asia/vietnam.html
#   raw/VNP46A4/*.h5                        as in 1_commune_data.R
#   data/expressway_segments_dated.gpkg     OSM expressway segments with official opening dates (this package)
# Output: columns appended to data/vn_communes.csv. One process.
suppressMessages({library(sf); library(terra)})
sf_use_s2(FALSE)
Z24 <- paste0("/vsizip/", normalizePath("raw/vietnam-240101-free.shp.zip"))
xa <- st_make_valid(st_read("raw/gadm41_VNM.gpkg", layer = "ADM_ADM_3", quiet = TRUE)[, "GID_3"])
xa_m <- st_transform(xa, 32648)
out <- data.frame(GID_3 = xa$GID_3)
share_in <- function(G, nm) {
  K <- st_union(st_make_valid(G)); ki <- st_intersection(xa_m[, "GID_3"], K)
  a <- tapply(as.numeric(st_area(ki)), ki$GID_3, sum); v <- rep(0, nrow(xa_m)); v[match(names(a), xa_m$GID_3)] <- a / 1e6; out[[nm]] <<- v
}
len_in <- function(L, nm) {
  M <- st_union(L); mi <- st_intersection(xa_m[, "GID_3"], M)
  l <- tapply(as.numeric(st_length(mi)), mi$GID_3, sum); v <- rep(0, nrow(xa_m)); v[match(names(l), xa_m$GID_3)] <- l / 1e3; out[[nm]] <<- v
}
lu <- st_read(file.path(Z24, "gis_osm_landuse_a_free_1.shp"), query = "SELECT * FROM gis_osm_landuse_a_free_1 WHERE fclass = 'industrial'", quiet = TRUE)
lu <- st_transform(st_make_valid(lu), 32648)
share_in(lu, "industrial_km2_240101")
share_in(lu[as.numeric(st_area(lu)) >= 5e5, ], "industrial_large_km2_240101")
rd <- st_transform(st_read(file.path(Z24, "gis_osm_roads_free_1.shp"), query = "SELECT osm_id, fclass FROM gis_osm_roads_free_1", quiet = TRUE), 32648)
len_in(rd[rd$fclass == "motorway", ], "motorway_km_240101")
rl <- as.numeric(st_length(rd)); mp <- suppressWarnings(st_point_on_surface(st_geometry(rd)))
j <- st_intersects(mp, xa_m); jj <- vapply(j, function(z) if (length(z)) z[1] else NA_integer_, 1L)
v <- tapply(rl, jj, sum); out$road_km_all_240101 <- 0; out$road_km_all_240101[as.integer(names(v))] <- v / 1e3   # all roads, by segment midpoint
rm(rd, mp); gc()
g <- st_transform(st_read("data/expressway_segments_dated.gpkg", quiet = TRUE), 32648)
dmo <- as.Date(ifelse(g$opening_date == "", NA, g$opening_date))
len_in(g[!is.na(dmo) & dmo < as.Date("2024-01-01"), ], "motorway_open_km_2024")
len_in(g[!is.na(dmo) & dmo < as.Date("2014-01-01"), ], "motorway_open_km_2014")
len_in(g[is.na(dmo), ], "motorway_undated_km")
light <- function(year) {
  fs <- list.files("raw/VNP46A4", pattern = paste0("A", year, "001"), full.names = TRUE)
  rs <- lapply(fs, function(f) { r <- rast(f, subds = "AllAngle_Composite_Snow_Free"); r[r == 65535] <- NA; r }); do.call(mosaic, rs)
}
inn <- st_buffer(xa_m, -500); emp <- st_is_empty(inn)
inn_ll <- st_transform(inn[!emp, ], 4326)
for (year in c(2014, 2024)) {
  e <- extract(light(year), vect(inn_ll), fun = mean, na.rm = TRUE, exact = TRUE, ID = FALSE)
  v <- rep(NA_real_, nrow(xa)); v[!emp] <- e[[1]]; out[[paste0("rad", year, "_int500")]] <- v
}
out$area_int500_km2 <- 0; out$area_int500_km2[!emp] <- as.numeric(st_area(inn[!emp, ])) / 1e6
a0 <- st_transform(st_make_valid(st_read("raw/gadm41_VNM.gpkg", layer = "ADM_ADM_0", quiet = TRUE)), 32648)
bl <- st_cast(st_boundary(st_union(a0)), "MULTILINESTRING")
out$edge500 <- as.integer(lengths(st_is_within_distance(xa_m, bl, 500)) > 0)
d <- read.csv("data/vn_communes.csv"); d <- d[, setdiff(names(d), setdiff(names(out), "GID_3"))]
stopifnot(all(d$GID_3 == out$GID_3))
write.csv(cbind(d, out[, -1]), "data/vn_communes.csv", row.names = FALSE)
cat("communes with empty 500 m interior:", sum(emp), " edge communes:", sum(out$edge500), "\n")
