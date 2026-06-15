import glob
import pandas as pd
import numpy as np

dir_path = r'D:/desktop/CS2_9/CS2_9/'  # Excel 所在目录
paths = glob.glob(dir_path + '*.xlsx')
print(f'Found {len(paths)} Excel files')

# 按每个 Excel 的 Date_Time 第一行排序
dates = []
for p in paths:
    df = pd.read_excel(p, sheet_name=1)
    # 转为 datetime，防止按字符串排序
    dates.append(pd.to_datetime(df['Date_Time'][0]))

idx = np.argsort(dates)
paths_sorted = np.array(paths)[idx]

# 存放所有数据
all_data = []
cycle_offset = 0  # Cycle_Index 偏移量

for p in paths_sorted:
    df = pd.read_excel(p, sheet_name=1)
    df = df.iloc[:, :10]  # 只保留前 10 列
    # 重新生成 Cycle_Index
    df['Cycle_Index'] = df['Cycle_Index'] + cycle_offset
    all_data.append(df)
    cycle_offset = df['Cycle_Index'].max()  # 更新偏移量

# 合并为一个 DataFrame
df_all = pd.concat(all_data, ignore_index=True)

# 保存到 CSV
df_all.to_csv(r'D:/desktop/sorted_data.csv', index=False)
print('Saved merged_sorted_data.csv')
