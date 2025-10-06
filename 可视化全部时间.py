import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os
import glob
from scipy.signal import spectrogram
import pickle
import random
from librosa.feature import melspectrogram
from librosa import power_to_db
from librosa.display import specshow
from tqdm import tqdm
from scipy.io import savemat
from filterpy.kalman import KalmanFilter
import warnings

warnings.filterwarnings("error")

# 验证集文件列表
pkl_files_val = ['data/ST7181JR.pkl', 'data/SC4352FV.pkl', 'data/SC4261FM.pkl', 'data/SC4751EC.pkl',
                 'data/SC4522EM.pkl', 'data/SC4121EC.pkl', 'data/SC4511EJ.pkl', 'data/SC4171EU.pkl',
                 'data/ST7192JR.pkl', 'data/ST7051JA.pkl', 'data/SC4381FC.pkl', 'data/SC4621EV.pkl',
                 'data/ST7211JJ.pkl', 'data/SC4421EA.pkl', 'data/SC4181EC.pkl', 'data/SC4481FV.pkl',
                 'data/SC4252EU.pkl', 'data/ST7212JJ.pkl', 'data/SC4272FM.pkl']

# 测试集文件列表
pkl_files_test = ['data/SC4442EV.pkl', 'data/SC4412EM.pkl', 'data/SC4321EC.pkl', 'data/SC4452FW.pkl',
                  'data/ST7171JA.pkl', 'data/SC4262FC.pkl', 'data/SC4331FV.pkl', 'data/SC4081EC.pkl',
                  'data/SC4741EA.pkl', 'data/SC4091EC.pkl', 'data/SC4801GC.pkl', 'data/SC4382FW.pkl',
                  'data/SC4602EJ.pkl', 'data/ST7202JO.pkl', 'data/SC4152JA.pkl', 'data/SC4232EV.pkl',
                  'data/SC4772GC.pkl', 'data/SC4202EC.pkl', 'data/SC4342FA.pkl']

# 训练集文件列表
pkl_files_train = ['data/SC4611EG.pkl', 'data/SC4061EC.pkl', 'data/SC4021EH.pkl', 'data/SC4101EC.pkl',
                   'data/ST7011JP.pkl', 'data/SC4631EM.pkl', 'data/SC4402EW.pkl', 'data/SC4351FA.pkl',
                   'data/SC4162EC.pkl', 'data/SC4712EA.pkl', 'data/SC4062EC.pkl', 'data/SC4711EC.pkl',
                   'data/SC4582GP.pkl', 'data/SC4762EG.pkl', 'data/SC4722EM.pkl', 'data/ST7121JE.pkl',
                   'data/SC4552FW.pkl', 'data/SC4652EG.pkl', 'data/ST7222JA.pkl', 'data/SC4041EC.pkl',
                   'data/SC4572FC.pkl', 'data/SC4571FV.pkl', 'data/ST7101JE.pkl', 'data/SC4371FA.pkl',
                   'data/SC4622EJ.pkl', 'data/SC4221EJ.pkl', 'data/SC4311EC.pkl', 'data/SC4292GC.pkl',
                   'data/SC4051EC.pkl', 'data/SC4592GY.pkl', 'data/ST7082JW.pkl', 'data/SC4212EC.pkl',
                   'data/ST7012JP.pkl', 'data/SC4462FJ.pkl', 'data/SC4601EC.pkl', 'data/SC4811GG.pkl',
                   'data/SC4542FW.pkl', 'data/SC4661EJ.pkl', 'data/SC4541FA.pkl', 'data/SC4761EP.pkl',
                   'data/SC4142EU.pkl', 'data/ST7191JR.pkl', 'data/SC4651EP.pkl', 'data/SC4641EP.pkl',
                   'data/SC4401EC.pkl', 'data/SC4152EC.pkl', 'data/SC4422EA.pkl', 'data/ST7052JA.pkl',
                   'data/ST7172JA.pkl', 'data/SC4291GA.pkl', 'data/ST7081JW.pkl', 'data/SC4031EC.pkl',
                   'data/ST7221JA.pkl', 'data/SC4071EC.pkl', 'data/SC4312EM.pkl', 'data/SC4122EV.pkl',
                   'data/ST7122JE.pkl', 'data/ST7151JA.pkl', 'data/SC4491GJ.pkl', 'data/SC4242EA.pkl',
                   'data/SC4112EC.pkl', 'data/SC4011EH.pkl', 'data/SC4222EC.pkl', 'data/ST7072JA.pkl',
                   'data/SC4771GC.pkl', 'data/SC4282GC.pkl', 'data/SC4581GM.pkl', 'data/SC4362FC.pkl',
                   'data/SC4172EC.pkl', 'data/ST7042JO.pkl', 'data/ST7162JM.pkl', 'data/SC4591GY.pkl',
                   'data/ST7201JO.pkl', 'data/SC4322EC.pkl', 'data/SC4431EM.pkl', 'data/SC4281GC.pkl',
                   'data/SC4502EM.pkl', 'data/SC4672GV.pkl', 'data/SC4482FJ.pkl', 'data/SC4702EA.pkl',
                   'data/SC4131EC.pkl', 'data/SC4111EC.pkl', 'data/SC4001EC.pkl', 'data/SC4271FC.pkl',
                   'data/SC4662EJ.pkl', 'data/SC4201EC.pkl', 'data/ST7111JE.pkl', 'data/SC4701EC.pkl',
                   'data/SC4141EU.pkl', 'data/SC4822GC.pkl', 'data/SC4561FJ.pkl', 'data/SC4732EJ.pkl',
                   'data/SC4551FC.pkl', 'data/SC4671GJ.pkl', 'data/SC4531EM.pkl', 'data/SC4161EC.pkl',
                   'data/SC4501EW.pkl', 'data/SC4191EP.pkl', 'data/SC4532EV.pkl', 'data/SC4731EM.pkl',
                   'data/SC4251EP.pkl', 'data/SC4472FA.pkl', 'data/SC4461FA.pkl', 'data/ST7182JR.pkl',
                   'data/ST7041JO.pkl', 'data/SC4092EC.pkl', 'data/SC4812GV.pkl', 'data/SC4302EV.pkl',
                   'data/ST7242JO.pkl', 'data/SC4492GJ.pkl', 'data/SC4632EA.pkl', 'data/SC4642EP.pkl',
                   'data/SC4052EC.pkl', 'data/ST7091JE.pkl', 'data/SC4411EJ.pkl', 'data/ST7241JO.pkl',
                   'data/SC4432EM.pkl', 'data/SC4241EC.pkl', 'data/ST7112JE.pkl', 'data/SC4211EC.pkl',
                   'data/SC4032EP.pkl', 'data/SC4192EV.pkl', 'data/SC4451FY.pkl', 'data/SC4332FC.pkl',
                   'data/SC4082EP.pkl', 'data/ST7102JE.pkl', 'data/ST7062JR.pkl', 'data/SC4012EC.pkl',
                   'data/SC4441EC.pkl', 'data/ST7161JM.pkl', 'data/SC4802GV.pkl', 'data/SC4752EM.pkl',
                   'data/SC4821GC.pkl', 'data/SC4102EC.pkl', 'data/SC4042EC.pkl', 'data/SC4512EW.pkl',
                   'data/SC4742EC.pkl', 'data/SC4151EC.pkl', 'data/SC4471FA.pkl', 'data/SC4022EJ.pkl',
                   'data/SC4072EH.pkl', 'data/SC4301EC.pkl', 'data/ST7061JR.pkl', 'data/SC4372FC.pkl',
                   'data/SC4562FJ.pkl', 'data/SC4721EC.pkl', 'data/SC4612EA.pkl', 'data/SC4341FA.pkl',
                   'data/SC4182EC.pkl', 'data/SC4231EJ.pkl', 'data/SC4002EC.pkl', 'data/ST7022JM.pkl']


def get_most_frequent_label(labels):
    """获取标签列表中出现频率最高的标签"""
    unique_labels = np.unique(labels)
    label_counts = {}
    for unique_label in unique_labels:
        label_counts[unique_label] = sum(labels == unique_label)

    most_frequent_label = unique_labels[0]
    for key, value in label_counts.items():
        if value > label_counts[most_frequent_label]:
            most_frequent_label = key

    return most_frequent_label


def filter(data):
    """使用卡尔曼滤波器对数据进行滤波"""
    kf = KalmanFilter(dim_x=2, dim_z=1)
    kf.H = np.array([[1, 0]])  # 观测矩阵
    kf.R = np.array([[1]])  # 观测噪声协方差矩阵
    kf.Q = np.array([[0.01, 0], [0, 0.01]])  # 过程噪声协方差矩阵
    kf.x = np.array([[0], [0]])  # 初始状态均值
    kf.P = np.array([[1, 0], [0, 1]])  # 初始状态协方差矩阵
    filter_data = []
    for z in data:
        kf.predict()  # 预测步骤
        kf.update(z)  # 更新步骤，z为当前观测值
        x = kf.x
        filter_data.append(x[0, 0])
    return filter_data


def get_data(data_group):
    """处理指定组别的数据并生成完整的波形图和频谱图（不进行30秒切片）"""
    # 自定义文件选择逻辑（SC4001到SC4212，排除特定文件）
    pkl_files = []
    for i in range(4001, 4212):
        if i in [4152, 4172]:
            continue
        _file = glob.glob(f'data/SC{i}*pkl')
        pkl_files = pkl_files + _file

    # 采样率
    FS = 100
    # 梅尔频谱参数
    n_fft = 256
    hop_length = 64
    n_mels = 64

    # 用于存储验证集/测试集的整体数据（训练集按文件单独存储）
    global_data_list = []
    global_label_list = []

    for pkl_file in tqdm(pkl_files):
        file_name = os.path.basename(pkl_file).split('.pkl')[0]
        # 跳过不存在的文件（避免glob匹配失败）
        if not os.path.exists(pkl_file):
            print(f"警告：文件 {pkl_file} 不存在，已跳过")
            continue

        try:
            df = pd.read_pickle(pkl_file)
        except Exception as e:
            print(f"读取文件 {pkl_file} 失败：{str(e)}，已跳过")
            continue

        # 提取完整的Ch1数据和标签（避免空数据）
        if 'EEG Fpz-Cz' not in df.columns or 'label' not in df.columns:
            print(f"文件 {pkl_file} 缺少关键列（EEG Fpz-Cz 或 label），已跳过")
            continue
        ch1_full = df['EEG Fpz-Cz'].values
        label_full = df['label'].values
        if len(ch1_full) == 0 or len(label_full) == 0:
            print(f"文件 {pkl_file} 数据为空，已跳过")
            continue

        # 计算整体最频繁标签（代表该文件的主要状态）
        most_freq_label = get_most_frequent_label(label_full)

        # 卡尔曼滤波（处理完整数据）
        ch1_filter_full = filter(ch1_full)
        ch1_filter_full = np.array(ch1_filter_full)

        # 确保滤波后的数据长度与原始数据一致（避免滤波过程中长度偏差）
        if len(ch1_filter_full) != len(ch1_full):
            ch1_filter_full = np.interp(
                np.linspace(0, len(ch1_filter_full) - 1, len(ch1_full)),
                np.arange(len(ch1_filter_full)),
                ch1_filter_full
            )

        # ---------------------- 绘制完整波形对比图 ----------------------
        # 生成与原始数据匹配的时间轴（单位：秒）
        t_full = np.arange(len(ch1_full)) / FS
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 6), sharex=True)

        # 原始波形
        ax1.plot(t_full, ch1_full, color='#1f77b4', alpha=0.8)
        ax1.set_ylabel('Amplitude', fontsize=10)
        ax1.set_title(f'Full EEG Waveform (Fpz-Cz) - {file_name}\nMain Label: {most_freq_label}', fontsize=12)
        ax1.grid(True, alpha=0.3)

        # 滤波后波形
        ax2.plot(t_full, ch1_filter_full, color='#ff7f0e', alpha=0.8)
        ax2.set_ylabel('Amplitude', fontsize=10)
        ax2.set_xlabel('Time (seconds)', fontsize=10)
        ax2.grid(True, alpha=0.3)

        # 统一x轴范围（避免自动缩放导致的偏差）
        ax2.set_xlim(0, t_full[-1])
        plt.tight_layout()
        plt.show()

        # ---------------------- 绘制完整频谱对比图 ----------------------
        # 数据标准化（避免幅值差异影响频谱可视化）
        try:
            ch1_norm = (ch1_full - np.mean(ch1_full)) / np.std(ch1_full)
            ch1_filter_norm = (ch1_filter_full - np.mean(ch1_filter_full)) / np.std(ch1_filter_full)
        except ZeroDivisionError:
            print(f"文件 {pkl_file} 数据标准差为0，无法标准化，已跳过频谱绘制")
            continue

        # 计算完整数据的梅尔频谱
        Sxx_full = melspectrogram(
            y=ch1_norm, sr=FS, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels
        )
        Sxx_full = power_to_db(Sxx_full, ref=np.max)  # 转换为分贝值

        Sxx_filter_full = melspectrogram(
            y=ch1_filter_norm, sr=FS, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels