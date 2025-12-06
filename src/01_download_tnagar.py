import numpy as np
import geopandas as gpd
from shapely.geometry import Polygon
import random

def generate_random_buildings(n=150):
    buildings = []
    for _ in range(n):
        x = random.uniform(0, 200)
        y = random.uniform(0, 200)
        w = random.uniform(8, 16)
        h = random.uniform(8, 16)
        poly = Polygon([
            (x, y),
            (x + w, y),
            (x + w, y + h),
            (x, y + h)
        ])
        buildings.append(poly)

    gdf = gpd.GeoDataFrame(geometry=buildings, crs="EPSG:4326")
    gdf.to_file("C:/ATCA/data/city_buildings.geojson", driver="GeoJSON")

    print("Buildings created:", len(buildings))

generate_random_buildings()
