"""
数据扰动工具模块。

本模块提供了对输入数据进行随机扰动的功能，用于数据增强或鲁棒性测试。
支持两种扰动方式：
- 零值扰动 (zero_noise): 将随机选中的数据点置零，模拟传感器缺失等场景。
- 高斯扰动 (gaussian_noise): 为随机选中的数据点添加高斯噪声，模拟测量误差。
"""

import numpy as np


def get_disturb_indices(data, rate):
    """
    根据给定的扰动比例，随机选取待扰动数据点的索引。

    从数据中除去最后一维（特征维度）后的所有元素中，
    按指定比例随机抽取不重复的索引位置。

    Args:
        data(np.ndarray): 输入数据张量，形状为 (..., feature_dim)。
        rate(float): 扰动比例，取值范围 [0, 1]，表示被扰动元素占总元素的比例。

    Returns:
        tuple: 包含两个元素：
            - indices(tuple of np.ndarray): 被选中元素在原始数组中的多维索引。
            - num_elements_to_noise(int): 被选中的元素总数。
    """
    shape = data.shape
    total_elements = np.prod(shape[:-1])  # 除最后一维外的所有元素总数
    num_elements_to_noise = int(total_elements * rate)  # 需要扰动的元素数量
    random_indices = np.random.choice(total_elements, num_elements_to_noise, replace=False)
    indices = np.unravel_index(random_indices, shape[:-1])  # 将一维索引转换为多维索引
    return indices, num_elements_to_noise


def zero_noise(data, rate, dim=None):
    """
    对数据施加零值扰动：将随机选中的数据点置为 0。

    用于模拟传感器故障、数据缺失等场景下的鲁棒性测试。

    Args:
        data(np.ndarray): 输入数据张量，形状为 (..., feature_dim)。该数组会被原地修改。
        rate(float): 扰动比例，取值范围 [0, 1]。
        dim(int, optional): 需要扰动的特征维度数。若为 None，则扰动全部特征维度。

    Returns:
        np.ndarray: 扰动后的数据（与输入为同一对象，已被原地修改）。
    """
    if dim is None:
        dim = data.shape[-1]
    for i in range(dim):
        indices, num_elements_to_noise = get_disturb_indices(data, rate)
        data[indices + (i, )] = 0  # 将选中位置的第 i 个特征维度置零
    return data


def gaussian_noise(data, rate, mean, std, dim=None):
    """
    对数据施加高斯噪声扰动：为随机选中的数据点叠加服从正态分布的噪声。

    用于模拟传感器测量误差、数据传输干扰等场景。

    Args:
        data(np.ndarray): 输入数据张量，形状为 (..., feature_dim)。该数组会被原地修改。
        rate(float): 扰动比例，取值范围 [0, 1]。
        mean(list or np.ndarray): 各特征维度高斯噪声的均值列表，长度应等于 dim。
        std(list or np.ndarray): 各特征维度高斯噪声的标准差列表，长度应等于 dim。
        dim(int, optional): 需要扰动的特征维度数。若为 None，则扰动全部特征维度。

    Returns:
        np.ndarray: 扰动后的数据（与输入为同一对象，已被原地修改）。

    Raises:
        AssertionError: 当 mean 或 std 的长度与 dim 不一致时抛出。
    """
    if dim is None:
        dim = data.shape[-1]
    assert (len(mean) == dim), 'The number of data features is different from the number of Gaussian distributions.'
    for i in range(dim):
        indices, num_elements_to_noise = get_disturb_indices(data, rate)
        noise = np.random.normal(loc=mean[i], scale=std[i], size=num_elements_to_noise)
        data[indices + (i, )] += noise  # 将生成的噪声叠加到选中位置
    return data


if __name__ == '__main__':
    # 简单的模块自测示例：对一个 (2, 2, 2, 3) 的张量施加 40% 的高斯噪声
    data = np.random.random((2, 2, 2, 3))
    gaussian_noise(data, 0.4, [1,2], [2,1], 2)
