"""Extract the two OpenStreetMap layers used in the paper from the Geofabrik extract for Vietnam.
Input:  raw/vietnam-latest-free.gpkg (https://download.geofabrik.de/asia/vietnam.html, free GeoPackage; the paper uses the extract downloaded 13 December 2026).
Output: raw/osm_layers.gpkg with layers 'industrial' (landuse polygons, fclass = industrial) and 'motorway' (roads, fclass = motorway).
OpenStreetMap data (c) OpenStreetMap contributors, available under the Open Database License (ODbL 1.0)."""
import geopandas as gpd
GP = "raw/vietnam-latest-free.gpkg"; OUT = "raw/osm_layers.gpkg"; CRS = 32648      # UTM 48N
lu = gpd.read_file(GP, layer="gis_osm_landuse_a_free", where="fclass = 'industrial'").to_crs(CRS)
mw = gpd.read_file(GP, layer="gis_osm_roads_free", where="fclass = 'motorway'").to_crs(CRS)
lu[["osm_id", "geometry"]].to_file(OUT, layer="industrial", driver="GPKG")
mw[["osm_id", "geometry"]].to_file(OUT, layer="motorway", driver="GPKG")
print("industrial polygons:", len(lu), " motorway segments:", len(mw))
