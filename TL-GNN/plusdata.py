import pandas as pd

dir_path = r'D:/PyCharm/code/py_project/CALCE/CS2_38.csv'  # CSV 文件路径
df = pd.read_csv(dir_path)


print(df.head())      # 查看前几行
print(df.columns)     # 查看列名
print(df.shape)

