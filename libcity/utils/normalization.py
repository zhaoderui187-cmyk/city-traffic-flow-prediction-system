"""
数据归一化工具模块。

本模块提供了多种数据归一化（Scaler）实现，用于在模型训练前对输入数据进行
标准化处理，在模型预测后对输出进行逆归一化还原。支持的归一化方式包括：
- NoneScaler: 不进行归一化
- NormalScaler: 最大值归一化
- StandardScaler: Z-score 标准化
- MinMax01Scaler: Min-Max 归一化到 [0, 1]
- MinMax11Scaler: Min-Max 归一化到 [-1, 1]
- LogScaler: 对数归一化
"""

import numpy as np


class Scaler:
    """
    归一化器的抽象基类。

    定义了归一化（transform）和逆归一化（inverse_transform）的统一接口，
    所有具体的归一化器都应继承本类并实现这两个方法。
    """

    def transform(self, data):
        """
        对数据进行归一化处理。

        Args:
            data(np.ndarray): 待归一化的原始数据。

        Returns:
            np.ndarray: 归一化后的数据。
        """
        raise NotImplementedError("Transform not implemented")

    def inverse_transform(self, data):
        """
        对已归一化的数据进行逆变换，还原为原始尺度。

        Args:
            data(np.ndarray): 已归一化的数据。

        Returns:
            np.ndarray: 还原为原始尺度的数据。
        """
        raise NotImplementedError("Inverse_transform not implemented")


class NoneScaler(Scaler):
    """
    空归一化器，不做任何变换直接返回原始数据。

    适用于数据已经过预处理或不需要归一化的场景。
    """

    def transform(self, data):
        return data

    def inverse_transform(self, data):
        return data


class NormalScaler(Scaler):
    """
    最大值归一化器。

    将数据除以最大值进行缩放，适用于数据分布集中在正数域的场景。
    归一化公式: x = x / max

    Args:
        maxx: 数据的最大值，用于归一化和逆归一化的缩放因子。
    """

    def __init__(self, maxx):
        self.max = maxx

    def transform(self, data):
        return data / self.max

    def inverse_transform(self, data):
        return data * self.max


class StandardScaler(Scaler):
    """
    Z-score 标准化器。

    将数据标准化为均值为0、标准差为1的分布。
    归一化公式: x = (x - mean) / std

    Args:
        mean: 数据的均值。
        std: 数据的标准差。
    """

    def __init__(self, mean, std):
        self.mean = mean
        self.std = std

    def transform(self, data):
        return (data - self.mean) / self.std

    def inverse_transform(self, data):
        return (data * self.std) + self.mean


class MinMax01Scaler(Scaler):
    """
    Min-Max 归一化器，将数据缩放到 [0, 1] 区间。

    归一化公式: x = (x - min) / (max - min)

    Args:
        minn: 数据的最小值。
        maxx: 数据的最大值。
    """

    def __init__(self, minn, maxx):
        self.min = minn
        self.max = maxx

    def transform(self, data):
        return (data - self.min) / (self.max - self.min)

    def inverse_transform(self, data):
        return data * (self.max - self.min) + self.min


class MinMax11Scaler(Scaler):
    """
    Min-Max 归一化器，将数据缩放到 [-1, 1] 区间。

    先执行标准 Min-Max 归一化到 [0, 1]，再线性映射到 [-1, 1]。
    归一化公式: x = (x - min) / (max - min) * 2 - 1

    Args:
        minn: 数据的最小值。
        maxx: 数据的最大值。
    """

    def __init__(self, minn, maxx):
        self.min = minn
        self.max = maxx

    def transform(self, data):
        return ((data - self.min) / (self.max - self.min)) * 2. - 1.

    def inverse_transform(self, data):
        return ((data + 1.) / 2.) * (self.max - self.min) + self.min


class LogScaler(Scaler):
    """
    对数归一化器。

    对数据取自然对数进行压缩，适用于数据分布具有长尾特征的场景。
    归一化公式: x = log(x + eps)
    逆变换公式: x = exp(x) - eps

    Args:
        eps(float): 极小值偏移量，避免对零值取对数导致负无穷。默认为 0.999。
    """

    def __init__(self, eps=0.999):
        self.eps = eps

    def transform(self, data):
        return np.log(data + self.eps)

    def inverse_transform(self, data):
        return np.exp(data) - self.eps
