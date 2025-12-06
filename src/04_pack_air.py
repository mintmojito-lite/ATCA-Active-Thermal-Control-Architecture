import numpy as np

coords = np.load("C:/ATCA/data/coords.npy", allow_pickle=True)
temp = np.load("C:/ATCA/data/temp.npy", allow_pickle=True)

np.save("C:/ATCA/data/air_voxels_temp.npy", {"coords": coords, "temp": temp})
print("air_voxels_temp.npy created.")
