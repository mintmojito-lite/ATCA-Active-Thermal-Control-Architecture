import numpy as np
import geopandas as gpd
from shapely.geometry import Point

buildings = gpd.read_file("C:/ATCA/data/tnagar_buildings.geojson")

# Extract building centroid points as voxel seeds
coords = []
temps = []

for _, row in buildings.iterrows():
    centroid = row.geometry.centroid
    coords.append([centroid.x, centroid.y, 10])  # height approx
    temps.append(36.5 + np.random.uniform(-1.5, 1.5))

data = {"coords": np.array(coords), "temps": np.array(temps)}
np.save("C:/ATCA/data/air_grid.npy", data)

print("Air grid saved: C:/ATCA/data/air_grid.npy")
