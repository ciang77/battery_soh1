import numpy as np
import pandas as pd

array = np.load('D:/pycharm/CALCE/CALCE.npy', allow_pickle=True)
df = pd.DataFrame(array)
print(array)