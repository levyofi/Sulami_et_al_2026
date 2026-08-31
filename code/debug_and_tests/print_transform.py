import rasterio
import pandas as pd

df = pd.read_csv('data/desert_maps.csv')
flight = df['Map'].iloc[0]
path = f"/data/idan/complete_subimages_cropped/{flight}/IR_1.tif"

with rasterio.open(path) as src:
    print(f"Flight: {flight}")
    print("Transform Matrix:")
    print(src.transform)
