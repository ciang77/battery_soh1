import numpy as np
import matplotlib.pyplot as plt
# 假设 curve 是你的曲线数据数组
curve = np.array([2, 3.5, 3.2, 3.7, 4.2, 2.1, 3.8, 2.9, 3.3, 4.1, 4.5, 2.8, 1.5])

mask = (curve >= 3) & (curve <= 4)
segment_starts = np.where(mask & ~np.roll(mask, 1))[0]
segment_ends = np.where(mask & ~np.roll(mask, -1))[0]

# 只取第一个片段
if segment_starts.size > 0 and segment_ends.size > 0:
    start, end = segment_starts[0], segment_ends[0] + 1  # 加1是因为切片的终点需要加1
    segment = curve[start:end]
    print("第一个片段：", segment)
else:
    print("未找到符合条件的片段")


print("未找到符合条件的片段")