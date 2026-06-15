import pandas as pd
import numpy as np
import glob
import os


def drop_outlier(array, count, bins):
    index = []
    range_ = np.arange(1, count, bins)
    for i in range_[:-1]:
        array_lim = array[i:i + bins]
        sigma = np.std(array_lim)
        mean = np.mean(array_lim)
        th_max, th_min = mean + sigma * 2, mean - sigma * 2
        idx = np.where((array_lim < th_max) & (array_lim > th_min))
        idx = idx[0] + i
        index.extend(list(idx))
    return np.array(index)


Battery_list = ['CS2_38']
dir_path = 'D:/desktop/'
Battery = {}
for name in Battery_list:
    print('Load Dataset ' + name + ' ...')
    path = glob.glob(dir_path + name + '/*.xlsx')
    dates = []
    all_data = []

    for p in path:
        df = pd.read_excel(p, sheet_name=1)
        print('Load ' + str(p) + ' ...')
        all_data.append(df)
        dates.append(df['Date_Time'][0])

    # 对文件路径按日期排序
    idx = np.argsort(dates)
    sorted_paths = np.array(path)[idx]

    # 读取排序后的文件的数据并拼接在一起
    concatenated_data = pd.DataFrame()
    for i, p in enumerate(sorted_paths):
        df = pd.read_excel(p, sheet_name=1)

        # 如果不是第一个文件
        if i > 0:
            # 获取前一个文件的最后一个 cycle_index
            last_cycle_index = concatenated_data['Cycle_Index'].iloc[-1]
            # 将后续文件的 cycle_index 调整为紧随上一个文件的 cycle_index
            df['Cycle_Index'] += last_cycle_index

        concatenated_data = pd.concat([concatenated_data, df], ignore_index=True)

    Battery[name] = concatenated_data

concatenated_data = concatenated_data[(concatenated_data['Step_Index'] == 2) | (concatenated_data['Step_Index'] == 4)]
selected_columns = [5,6,7,8]
concatenated_data=concatenated_data.iloc[:, selected_columns]
concatenated_data.to_csv('D:/desktop/CS2_38.csv', index=False)
import numpy as np