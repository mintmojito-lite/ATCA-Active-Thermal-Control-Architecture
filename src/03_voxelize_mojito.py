import numpy as np
import geopandas as gpd
from shapely.geometry import Point

print("🍹 Voxelizing Mojito City...")

buildings = gpd.read_file("C:/ATCA/data/mojito_buildings.geojson")
buildings = buildings.to_crs("EPSG:32644")

coords = []
temps = []

for idx, row in buildings.iterrows():
    geom = row.geometry
    minx, miny, maxx, maxy = geom.bounds
    
    xs = np.arange(minx, maxx, 3)
    ys = np.arange(miny, maxy, 3)

    for x in xs:
        for y in ys:
            if geom.contains(Point(x, y)):
                for z in range(0, 45, 5):
                    coords.append([x, y, z])
                    temps.append(36 + np.random.uniform(-2, 2))

    print(f"Progress: {((idx+1)/len(buildings))*100:.1f}%", end="\r")

coords = np.array(coords)
temps = np.array(temps)

np.save("C:/ATCA/data/mojito_air.npy", {"coords": coords, "temps": temps})

print("\nDone ✔ Airflow grid generated!")
print("Total Voxels:", len(coords))
