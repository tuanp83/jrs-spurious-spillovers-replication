# Point on surface of each commune (km, UTM 48N) and connected component of the contiguity graph.
# Input: raw/gadm41_VNM.gpkg, raw/W_queen.rds (from 1_commune_data.R). Output: data/vn_communes_coords_km.csv
suppressMessages({library(sf); library(spdep)})
xa <- st_transform(st_make_valid(st_read("raw/gadm41_VNM.gpkg", layer = "ADM_ADM_3", quiet = TRUE)), 32648)
xy <- st_coordinates(st_point_on_surface(xa)) / 1000
cc <- n.comp.nb(readRDS("raw/W_queen.rds"))
write.csv(data.frame(GID_3 = xa$GID_3, x_km = xy[, 1], y_km = xy[, 2], component = cc$comp.id), "data/vn_communes_coords_km.csv", row.names = FALSE)
