import numpy as np
import pyvista as pv
from scipy.interpolate import griddata
from scipy.ndimage import gaussian_filter

# Load data
vox = np.load("C:/ATCA/data/vox.npy")
temps = np.load("C:/ATCA/data/temps.npy")
cooling = temps - 1.3

# Create high-resolution 3D structured grid for volumetric rendering
x_min, y_min, z_min = vox.min(axis=0)
x_max, y_max, z_max = vox.max(axis=0)

# Create a dense grid for smooth interpolation
resolution = 80  # Higher resolution for smoother visualization
x = np.linspace(x_min, x_max, resolution)
y = np.linspace(y_min, y_max, resolution)
z = np.linspace(z_min, z_max, resolution)
grid_x, grid_y, grid_z = np.meshgrid(x, y, z, indexing='ij')

# Interpolate temperature data onto the structured grid
print("Interpolating temperature data onto 3D grid...")
grid_temp_before = griddata(vox, temps, (grid_x, grid_y, grid_z), method='linear', fill_value=temps.min())
grid_temp_after = griddata(vox, cooling, (grid_x, grid_y, grid_z), method='linear', fill_value=cooling.min())

# Apply Gaussian smoothing for realistic heat diffusion appearance
grid_temp_before = gaussian_filter(grid_temp_before, sigma=1.2)
grid_temp_after = gaussian_filter(grid_temp_after, sigma=1.2)

# Create structured grids
grid_before = pv.StructuredGrid(grid_x, grid_y, grid_z)
grid_before["Temperature (°C)"] = grid_temp_before.flatten(order='F')

grid_after = pv.StructuredGrid(grid_x, grid_y, grid_z)
grid_after["Temperature (°C)"] = grid_temp_after.flatten(order='F')

# Create building footprint visualization
building_points = pv.PolyData(vox)
building_points["height"] = vox[:, 2]

# Setup professional plotter with enhanced window
p = pv.Plotter(shape=(1, 2), window_size=(1920, 1080), lighting='three lights')

# Custom colormap for temperature (professional thermal gradient)
cmap = 'turbo'  # Modern, perceptually uniform colormap

# ============ LEFT PANEL: BEFORE COOLING ============
p.subplot(0, 0)
p.add_text("Before Cooling - Urban Heat Island Effect", 
           position='upper_edge', font_size=16, color='white', font='arial')

# Add volume rendering with opacity mapping
opacity = [0, 0.05, 0.1, 0.3, 0.6, 0.9]  # Gradual opacity for depth perception
p.add_volume(grid_before, scalars="Temperature (°C)", cmap=cmap, 
             opacity=opacity, shade=True, ambient=0.3, diffuse=0.7, specular=0.3)

# Add temperature isosurfaces for critical thresholds
hot_threshold = np.percentile(temps, 75)
isosurface_hot = grid_before.contour([hot_threshold], scalars="Temperature (°C)")
p.add_mesh(isosurface_hot, color='red', opacity=0.3, 
           label=f'Hot zones (>{hot_threshold:.1f}°C)', smooth_shading=True)

# Add building footprint as wireframe base
bounds = grid_before.bounds
base_plane = pv.Plane(center=[(bounds[0]+bounds[1])/2, (bounds[2]+bounds[3])/2, bounds[4]],
                      i_size=bounds[1]-bounds[0], j_size=bounds[3]-bounds[2],
                      i_resolution=20, j_resolution=20)
p.add_mesh(base_plane, color='gray', opacity=0.15, style='wireframe', line_width=1)

# Add axes and scale bar
p.add_axes(interactive=True, line_width=3, color='white')
p.add_scalar_bar(title="Temperature (°C)", n_labels=6, italic=False, 
                 bold=True, title_font_size=14, label_font_size=12,
                 position_x=0.05, position_y=0.05, width=0.4, height=0.08)

# Enhanced camera position for architectural view
p.camera_position = [(x_max*1.8, y_max*1.8, z_max*2.5),  # Camera position
                     ((x_min+x_max)/2, (y_min+y_max)/2, (z_min+z_max)/2),  # Focal point
                     (0, 0, 1)]  # View up
p.camera.zoom(1.1)

# ============ RIGHT PANEL: AFTER COOLING ============
p.subplot(0, 1)
p.add_text("After Cooling - ATCA System Active", 
           position='upper_edge', font_size=16, color='white', font='arial')

# Add volume rendering
p.add_volume(grid_after, scalars="Temperature (°C)", cmap=cmap, 
             opacity=opacity, shade=True, ambient=0.3, diffuse=0.7, specular=0.3)

# Add cooler temperature isosurface
cool_threshold = np.percentile(cooling, 50)
isosurface_cool = grid_after.contour([cool_threshold], scalars="Temperature (°C)")
p.add_mesh(isosurface_cool, color='cyan', opacity=0.3, 
           label=f'Cooled zones (<{cool_threshold:.1f}°C)', smooth_shading=True)

# Add building footprint
p.add_mesh(base_plane, color='gray', opacity=0.15, style='wireframe', line_width=1)

# Add axes and scale bar
p.add_axes(interactive=True, line_width=3, color='white')
p.add_scalar_bar(title="Temperature (°C)", n_labels=6, italic=False, 
                 bold=True, title_font_size=14, label_font_size=12,
                 position_x=0.05, position_y=0.05, width=0.4, height=0.08)

# Match camera position
p.camera_position = [(x_max*1.8, y_max*1.8, z_max*2.5),
                     ((x_min+x_max)/2, (y_min+y_max)/2, (z_min+z_max)/2),
                     (0, 0, 1)]
p.camera.zoom(1.1)

# Link cameras for synchronized navigation
p.link_views()

# Set background and enable anti-aliasing
p.set_background('black', top='#1a1a2e')  # Gradient background
p.enable_anti_aliasing('msaa')

print("\n=== 3D Volumetric Visualization ===")
print(f"Grid Resolution: {resolution}³ = {resolution**3:,} points")
print(f"Temperature Range (Before): {temps.min():.2f}°C - {temps.max():.2f}°C")
print(f"Temperature Range (After): {cooling.min():.2f}°C - {cooling.max():.2f}°C")
print(f"Average Cooling: {(temps.mean() - cooling.mean()):.2f}°C")
print("\nControls:")
print("  - Left Click + Drag: Rotate view")
print("  - Right Click + Drag: Pan view")
print("  - Scroll: Zoom in/out")
print("  - 'q': Quit visualization")

p.show()
