import numpy as np
import pywt
import matplotlib.pyplot as plt

# 生成一个示例二维时间序列数据（例如，多变量正弦波加噪声）
t = np.linspace(0, 1, 400)
signal1 = np.sin(2 * np.pi * 7 * t) + 0.5 * np.random.randn(t.size)
signal2 = np.cos(2 * np.pi * 5 * t) + 0.5 * np.random.randn(t.size)
data = np.vstack([signal1, signal2]).T

# 进行DWT去噪的函数
def denoise_signal(signal, wavelet='db4', level=4, threshold_scaling=1):
    coeffs = pywt.wavedec(signal, wavelet, level=level)
    threshold = threshold_scaling * np.sqrt(2 * np.log(len(signal)))
    coeffs_thresholded = [pywt.threshold(c, threshold, mode='soft') for c in coeffs]
    denoised_signal = pywt.waverec(coeffs_thresholded, wavelet)
    return denoised_signal

# 对每个特征进行DWT去噪
denoised_data = np.zeros_like(data)
for i in range(data.shape[1]):
    denoised_data[:, i] = denoise_signal(data[:, i])

# 绘制原始信号和去噪后的信号
plt.figure(figsize=(12, 8))

for i in range(data.shape[1]):
    plt.subplot(2, 2, i + 1)
    plt.plot(t, data[:, i])
    plt.title(f'Original Signal {i+1}')

    plt.subplot(2, 2, i + 3)
    plt.plot(t, denoised_data[:, i])
    plt.title(f'Denoised Signal {i+1}')

plt.tight_layout()
plt.show()