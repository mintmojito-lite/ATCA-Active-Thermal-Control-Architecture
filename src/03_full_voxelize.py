import numpy as np
import geopandas as gpd
from shapely.geometry import Point

gdf = gpd.read_file("C:/ATCA/data/city_buildings.geojson")

vox = []
temps = []

for poly in gdf.geometry:
    x_min, y_min, x_max, y_max = poly.bounds

    for x in np.arange(x_min, x_max, 4):  # **bigger spacing**
        for y in np.arange(y_min, y_max, 4):
            for z in np.arange(0, 60, 6):  # **taller buildings**
                p = Point(x, y)
                if poly.contains(p):
                    vox.append([x, y, z])

                    base_temp = 32
                    height_heat = z * 0.06
                    noise = np.random.uniform(-0.8, 0.8)

                    temps.append(base_temp + height_heat + noise)

vox = np.array(vox)
temps = np.array(temps)

np.save("C:/ATCA/data/vox.npy", vox)
np.save("C:/ATCA/data/temps.npy", temps)

print("Voxels:", vox.shape)
