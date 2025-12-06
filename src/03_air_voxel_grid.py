# 03_air_voxel_grid.py
import numpy as np
import geopandas as gpd
from shapely.geometry import Point

buildings = gpd.read_file("C:/ATCA/data/tnagar_buildings.geojson")

# Generate 3D voxel layer above buildings
coords = []
temps = []

for _, row in buildings.iterrows():
    if row.geometry.geom_type == "Polygon":
        for x, y in np.array(row.geometry.exterior.coords):
            for z in range(0, 40, 5):  # height layers (0m to 40m)
                coords.append([x, y, z])
                temps.append(36.5 + np.random.uniform(-1, 1))

data = {
    "coords": np.array(coords),
    "temps": np.array(temps),
}

np.save("C:/ATCA/data/air_voxels_temp.npy", data)
print("Saved 3D voxel air grid: C:/ATCA/data/air_voxels_temp.npy")
