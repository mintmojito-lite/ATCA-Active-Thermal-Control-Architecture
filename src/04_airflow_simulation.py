import numpy as np
import pyvista as pv
import geopandas as gpd
from shapely.geometry import Point

# Load buildings
buildings = gpd.read_file("../data/tnagar_buildings.geojson")
buildings = buildings.to_crs(epsg=32644)

# Constants
VOXEL_SIZE = 2
BASE_TEMP = 34  # Chennai typical surface temperature
TEMP_GRADIENT = -0.03  # temperature decreases with height

# Grid setup
minx, miny, maxx, maxy = buildings.total_bounds
x_range = np.arange(minx, maxx, VOXEL_SIZE)
y_range = np.arange(miny, maxy, VOXEL_SIZE)
z_range = np.arange(0, 30, VOXEL_SIZE)

print("Initializing airflow grid...")

# Wind direction (sea → land in Chennai)
WIND_X = -0.4  # east to west
WIND_Y = 0.0
WIND_Z = 0.05  # slight upward lift

air_voxels = []
temperature = []
wind_vectors = []

for x in x_range:
    for y in y_range:
        point = Point(x, y)
        if not buildings.contains(point).any():  # Only air cells
            for z in z_range:
                air_voxels.append([x, y, z])
                temperature.append(BASE_TEMP + z * TEMP_GRADIENT)
                wind_vectors.append([WIND_X, WIND_Y, WIND_Z])

air_voxels = np.array(air_voxels)
temperature = np.array(temperature)
wind_vectors = np.array(wind_vectors)

print("Air Voxels:", len(air_voxels))

# Visualization using PyVista
cloud = pv.PolyData(air_voxels)
cloud["vectors"] = wind_vectors  # store wind direction vectors
cloud["temperature"] = temperature  # additional field (not used yet)

# Create 3D arrow visualization
plotter = pv.Plotter()
plotter.add_arrows(cloud.points, cloud["vectors"] * 2)  # scale vectors for visibility
plotter.show(title="Chennai Airflow (Initial Wind Field)")
