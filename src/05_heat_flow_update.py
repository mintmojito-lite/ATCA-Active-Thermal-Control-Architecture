import numpy as np
import pyvista as pv
import geopandas as gpd
from shapely.geometry import Point

# Fix PyVista rendering issue
pv.set_plot_theme("dark")
# pv.start_xvfb()  # Uncomment if window doesn't show

# Load buildings
buildings = gpd.read_file("../data/tnagar_buildings.geojson")
buildings = buildings.to_crs(epsg=32644)

# Constants
VOXEL_SIZE = 2
BASE_TEMP = 34
TEMP_GRADIENT = -0.03
HEAT_UPDRAFT = 0.07
WIND_X, WIND_Y = -0.4, 0.0

# Grid bounds
minx, miny, maxx, maxy = buildings.total_bounds
x_range = np.arange(minx, maxx, VOXEL_SIZE)
y_range = np.arange(miny, maxy, VOXEL_SIZE)
z_range = np.arange(0, 30, VOXEL_SIZE)

print("Initializing temperature simulation...")

air = []
temp = []
vel = []

for x in x_range:
    for y in y_range:
        if not buildings.contains(Point(x, y)).any():
            for z in z_range:
                air.append([x, y, z])
                t = BASE_TEMP + z * TEMP_GRADIENT
                temp.append(t)
                vel.append([WIND_X, WIND_Y, z * HEAT_UPDRAFT])

air = np.array(air)
temp = np.array(temp)
vel = np.array(vel)

print("Air Voxels:", len(air))

# Simple update loop
for step in range(2):
    temp = temp + 0.05 * (vel[:,2])

# Save data for PINN
np.save("../data/air_voxels_temp.npy", {"coords": air, "temp": temp})
print("Saved voxel training data!")

# Visualize
cloud = pv.PolyData(air)
cloud["temp"] = temp

plotter = pv.Plotter(off_screen=False)
plotter.add_points(cloud, scalars="temp", render_points_as_spheres=True, point_size=5)
plotter.show(title="Heat Flow Evolving - Step Simulation")
