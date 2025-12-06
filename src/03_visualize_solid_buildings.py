import numpy as np
import pyvista as pv
from scipy.ndimage import gaussian_filter

# Load voxel centers & temperatures
vox = np.load("C:/ATCA/data/vox.npy")
temps = np.load("C:/ATCA/data/temps.npy")

# Smooth field for realistic heat map
temps_smooth = gaussian_filter(temps, sigma=3)

# Cooling stronger at high altitudes
cooling = temps_smooth - (0.015 * vox[:, 2])

# Convert voxel centers to uniform grid
# Normalize to integer grid indices
grid = np.round((vox - vox.min(axis=0)) / 4).astype(int)

# Build a 3D structured volume
shape = grid.max(axis=0) + 1
volume_before = np.full(shape, np.nan)
volume_after = np.full(shape, np.nan)

for i, (gx, gy, gz) in enumerate(grid):
    volume_before[gx, gy, gz] = temps_smooth[i]
    volume_after[gx, gy, gz] = cooling[i]

# Convert to PyVista UniformGrid
vol_before = pv.wrap(volume_before)
vol_after = pv.wrap(volume_after)

plotter = pv.Plotter(shape=(1, 2), window_size=(1600, 900))

plotter.subplot(0, 0)
plotter.add_text("Before Cooling", font_size=28)
plotter.add_volume(vol_before, cmap="coolwarm", opacity="sigmoid")
plotter.camera_position = "iso"

plotter.subplot(0, 1)
plotter.add_text("After Cooling", font_size=28)
plotter.add_volume(vol_after, cmap="coolwarm", opacity="sigmoid")
plotter.camera_position = "iso"

plotter.show()
