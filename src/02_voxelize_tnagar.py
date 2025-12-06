import geopandas as gpd
import numpy as np
from shapely.geometry import Polygon, Point
import pyvista as pv

# Load buildings
buildings = gpd.read_file("../data/tnagar_buildings.geojson")
buildings = buildings.to_crs(epsg=32644)  # UTM zone for Chennai (meters)

# Voxel settings
VOXEL_SIZE = 2  # meters per cube

# Get bounding box
minx, miny, maxx, maxy = buildings.total_bounds
minz, maxz = 0, 30  # Fixed height for basic modeling (30m buildings approx)

# Create voxel grid
x_range = np.arange(minx, maxx, VOXEL_SIZE)
y_range = np.arange(miny, maxy, VOXEL_SIZE)
z_range = np.arange(minz, maxz, VOXEL_SIZE)

print("Grid size:", len(x_range), len(y_range), len(z_range))

voxels = []

print("Voxelizing buildings...")

for _, row in buildings.iterrows():
    poly = row.geometry
    if isinstance(poly, Polygon):
        for x in x_range:
            for y in y_range:
                point = Point(x, y)
                if poly.contains(point):  # 2D building footprint check
                    for z in z_range:
                        voxels.append([x, y, z])

voxels = np.array(voxels)
print("Total Building Voxels:", len(voxels))

# Visualization using PyVista
cloud = pv.PolyData(voxels)
cloud["elevation"] = voxels[:, 2]

plotter = pv.Plotter()
plotter.add_points(cloud, render_points_as_spheres=True, point_size=5)
plotter.show(title="Voxelized Pondy Bazaar (3D)")
