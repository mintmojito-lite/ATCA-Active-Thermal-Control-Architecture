import numpy as np
import geopandas as gpd
from shapely.geometry import Polygon

print("🍹 Generating Mojito City buildings...")

grid_size = 30  # 30x30 buildings = 900 buildings
spacing = 25    # meters

buildings = []
total = grid_size * grid_size
count = 0

for i in range(grid_size):
    for j in range(grid_size):
        x = i * spacing
        y = j * spacing
        poly = Polygon([
            (x, y),
            (x + 20, y),
            (x + 20, y + 20),
            (x, y + 20)
        ])
        buildings.append(poly)

        count += 1
        pct = (count / total) * 100
        print(f"Progress: {pct:.1f}%", end="\r")

gdf = gpd.GeoDataFrame(geometry=buildings, crs="EPSG:32644")
gdf.to_file("C:/ATCA/data/mojito_buildings.geojson", driver="GeoJSON")

print("\nDone ✔ Mojito City Created!")
print("Total Buildings:", total)
