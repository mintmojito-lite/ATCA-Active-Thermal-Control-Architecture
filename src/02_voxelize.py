import numpy as np
import geopandas as gpd

gdf = gpd.read_file("C:/ATCA/data/tnagar_buildings.geojson")
gdf = gdf.to_crs(epsg=32644)

centers = [geom.representative_point().coords[0] for geom in gdf.geometry if geom.is_valid]
coords = np.array([[x, y, 0] for x, y in centers], dtype=np.float32)

np.save("C:/ATCA/data/coords.npy", coords)
print("coords.npy saved:", coords.shape)
