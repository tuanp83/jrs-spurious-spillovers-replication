# Commune variables (GADM 4.1 level 3, boundaries before July 2025) and queen contiguity.
# Inputs (not redistributed; see README):
#   raw/gadm41_VNM.gpkg       GADM 4.1, https://gadm.org/download_country.html (Vietnam, GeoPackage)
#   raw/VNP46A4/*.h5          NASA Black Marble VNP46A4 collection 2 (doi:10.5067/VIIRS/VNP46A4.002), tiles h28v06, h28v07 and h28v08, years 2014 and 2024
#   raw/osm_layers.gpkg       from 0_osm_layers.py
# Outputs: data/vn_communes.csv, data/vn_queen_pairs.csv, raw/W_queen.rds. One process.
suppressMessages({library(sf); library(terra); library(spdep)})
sf_use_s2(FALSE)
xa <- st_read("raw/gadm41_VNM.gpkg", layer = "ADM_ADM_3", quiet = TRUE)
xa <- st_make_valid(xa[, c("GID_3", "GID_2", "GID_1")])
light <- function(year) {
  fs <- list.files("raw/VNP46A4", pattern = paste0("A", year, "001"), full.names = TRUE)
  rs <- lapply(fs, function(f) { r <- rast(f, subds = "AllAngle_Composite_Snow_Free"); r[r == 65535] <- NA; r })
  do.call(mosaic, rs)
}
v <- vect(xa)
for (year in c(2014, 2024)) {
  e <- extract(light(year), v, fun = mean, na.rm = TRUE, exact = TRUE, ID = FALSE)
  xa[[paste0("rad", year)]] <- e[[1]]
}
xa_m <- st_transform(xa, 32648)
xa$area_km2 <- as.numeric(st_area(xa_m)) / 1e6
K <- st_union(st_make_valid(st_read("raw/osm_layers.gpkg", layer = "industrial", quiet = TRUE)))
ki <- st_intersection(xa_m[, "GID_3"], K)
a <- tapply(as.numeric(st_area(ki)), ki$GID_3, sum)
xa$industrial_km2 <- 0; xa$industrial_km2[match(names(a), xa$GID_3)] <- a / 1e6
M <- st_union(st_read("raw/osm_layers.gpkg", layer = "motorway", quiet = TRUE))
mi <- st_intersection(xa_m[, "GID_3"], M)
l <- tapply(as.numeric(st_length(mi)), mi$GID_3, sum)
xa$motorway_km <- 0; xa$motorway_km[match(names(l), xa$GID_3)] <- l / 1e3
nb <- poly2nb(xa_m, queen = TRUE, snap = 1)
saveRDS(nb, "raw/W_queen.rds")
write.csv(st_drop_geometry(xa), "data/vn_communes.csv", row.names = FALSE)
ed <- do.call(rbind, lapply(seq_along(nb), function(i) if (nb[[i]][1] > 0) cbind(i = i, j = nb[[i]])))
write.csv(ed, "data/vn_queen_pairs.csv", row.names = FALSE)
cat("communes:", nrow(xa), " without neighbors:", sum(card(nb) == 0), "\n")
