import geopandas as gpd
import numpy as np
from shapely.geometry import Point
import pyvista as pv

# Load buildings
buildings = gpd.read_file("../data/tnagar_buildings.geojson")
buildings = buildings.to_crs(epsg=32644)

# Voxel settings
VOXEL_SIZE = 2
minz, maxz = 0, 30  # 30m height

# Create XY ranges
minx, miny, maxx, maxy = buildings.total_bounds
x_range = np.arange(minx, maxx, VOXEL_SIZE)
y_range = np.arange(miny, maxy, VOXEL_SIZE)
z_range = np.arange(minz, maxz, VOXEL_SIZE)

print("Grid:", len(x_range), len(y_range), len(z_range))

air_voxels = []
temp_values = []

# Initialize temperature: higher near ground
BASE_TEMP = 34  # Chennai hot climate
TEMP_GRADIENT = -0.03  # cooler as altitude increases

print("Generating atmosphere...")

for x in x_range:
    for y in y_range:
        point = Point(x, y)
        if not buildings.contains(point).any():  # if not inside building
            for z in z_range:
                air_voxels.append([x, y, z])
                temp_values.append(BASE_TEMP + z * TEMP_GRADIENT)

air_voxels = np.array(air_voxels)
temp_values = np.array(temp_values)

print("Air Voxels:", len(air_voxels))

# PyVista Visualization
cloud = pv.PolyData(air_voxels)
cloud["temperature"] = temp_values

plotter = pv.Plotter()
plotter.add_points(cloud, render_points_as_spheres=True, point_size=5)
plotter.show(title="Atmosphere Field (Temp Gradient)")
