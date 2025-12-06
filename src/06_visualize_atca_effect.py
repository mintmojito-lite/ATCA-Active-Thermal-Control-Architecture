import numpy as np
import pyvista as pv
from rl_cooling_env import coords  # voxel positions

# Load data
data = np.load("C:/ATCA/data/air_voxels_temp.npy", allow_pickle=True).item()
temps_before = data["temps"]

# Load updated temps after ATCA integration
temps_after = np.load("C:/ATCA/data/atca_after.npy")

# PyVista point cloud setup
cloud_before = pv.PolyData(coords)
cloud_before["temperature"] = temps_before

cloud_after = pv.PolyData(coords)
cloud_after["temperature"] = temps_after

# Blue-to-red temperature scale
cmap = "coolwarm"

plotter = pv.Plotter(shape=(1, 2), window_size=(1600, 800))
plotter.add_text("ATCA-AI City Cooling Result", font_size=26)

# 🔥 Before Cooling
plotter.subplot(0, 0)
plotter.add_text("Before", font_size=20)
plotter.add_mesh(cloud_before, scalars="temperature", cmap=cmap, point_size=5)
plotter.view_isometric()

# ❄️ After Cooling
plotter.subplot(0, 1)
plotter.add_text("After", font_size=20)
plotter.add_mesh(cloud_after, scalars="temperature", cmap=cmap, point_size=5)
plotter.view_isometric()

plotter.link_views()
plotter.show()
