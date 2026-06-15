# 加载数据
import numpy as np
import matplotlib.pyplot as plt

import pandas as pd
import glob

def drop_outlier(array,count,bins):
    index = []
    range_ = np.arange(1,count,bins)
    for i in range_[:-1]:
        array_lim = array[i:i+bins]
        sigma = np.std(array_lim)
        mean = np.mean(array_lim)
        th_max,th_min = mean + sigma*2, mean - sigma*2
        idx = np.where((array_lim < th_max) & (array_lim > th_min))
        idx = idx[0] + i
        index.extend(list(idx))
    return np.array(index)

def load_data(Battery_list, dir_path, save_csv=True):
    Battery = {}
    for name in Battery_list:
        print('Load Dataset ' + name + ' ...')
        path = glob.glob(dir_path + name + '/*.xlsx')
        if not path:
            print(f'⚠️ 没有找到 {name} 的文件')
            continue

        # 用第一个文件的 Date_Time 作为排序依据
        dates = []
        for p in path:
            df = pd.read_excel(p, sheet_name=1)
            dates.append(df['Date_Time'][0])
        idx = np.argsort(dates)
        path_sorted = np.array(path)[idx]

        # 逐个读取并合并
        all_data = []
        cycle_offset = 0
        for p in path_sorted:
            df = pd.read_excel(p, sheet_name=1)

            # 调整 Cycle_Index（避免多个文件 cycle 累加错乱）
            if 'Cycle_Index' in df.columns:
                df['Cycle_Index'] = df['Cycle_Index'] + cycle_offset
                cycle_offset = df['Cycle_Index'].max()

            all_data.append(df)

        df_all = pd.concat(all_data, ignore_index=True)

        # 只保留前 10 列
        df_all = df_all.iloc[:, :10]

        Battery[name] = df_all

        if save_csv:
            df_all.to_csv(f'{dir_path}/{name}_merged.csv', index=False)
            print(f'✅ Saved {name}_merged.csv')

    return Battery

dir_path = 'D:/PyCharm/code/py_project/CALCE/'   # 注意最后要有 /
Battery_list = ['CS2_35', 'CS2_36', 'CS2_37', 'CS2_38']

Battery_data = load_data(Battery_list, dir_path)
print("程序结束")