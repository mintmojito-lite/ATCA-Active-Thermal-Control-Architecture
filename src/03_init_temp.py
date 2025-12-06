import numpy as np

coords = np.load("C:/ATCA/data/coords.npy", allow_pickle=True)
temp = np.random.uniform(32, 40, coords.shape[0])
np.save("C:/ATCA/data/temp.npy", temp)
