"""
数据工具模块。

本模块提供数据加载和处理的工具函数，主要包括：
- get_dataset: 根据配置动态加载数据集类
- generate_dataloader: 为等长样本生成标准 DataLoader（支持末尾补齐）
- generate_dataloader_pad: 为变长样本生成带填充功能的 DataLoader
"""

import importlib
import numpy as np
from torch.utils.data import DataLoader
import copy

from libcity.data.list_dataset import ListDataset
from libcity.data.batch import Batch, BatchPAD


def get_dataset(config):
    """
    根据配置中的 dataset_class 字段动态创建并返回对应的数据集实例。
    首先在 libcity.data.dataset 模块中查找，若未找到则在
    libcity.data.dataset.dataset_subclass 子模块中查找。

    Args:
        config (ConfigParser): 配置解析器对象，必须包含 'dataset_class' 字段

    Returns:
        AbstractDataset: 数据集实例

    Raises:
        AttributeError: 当指定的 dataset_class 在两个模块中都找不到时
    """
    try:
        return getattr(importlib.import_module('libcity.data.dataset'),
                       config['dataset_class'])(config)
    except AttributeError:
        try:
            return getattr(importlib.import_module('libcity.data.dataset.dataset_subclass'),
                           config['dataset_class'])(config)
        except AttributeError:
            raise AttributeError('dataset_class is not found')


def generate_dataloader(train_data, eval_data, test_data, feature_name,
                        batch_size, num_workers, shuffle=True,
                        pad_with_last_sample=False):
    """
    为等长样本创建训练、验证、测试的 DataLoader。
    使用自定义的 collator 函数将多个样本聚合为 Batch 对象。
    可选地对最后一个不足 batch_size 的 batch 进行末尾样本重复补齐。

    Args:
        train_data (list): 训练数据列表，每个元素为一个样本（通常为 [x, y] 的 tuple 或 list）
        eval_data (list): 验证数据列表，格式同 train_data
        test_data (list): 测试数据列表，格式同 train_data
        feature_name (dict): 特征名到数据类型的映射，描述输入和目标的名称与类型。
            应保证 len(feature_name) = len(每个样本)
        batch_size (int): 每个 batch 包含的样本数
        num_workers (int): DataLoader 的工作进程数，0 表示在主进程中加载数据
        shuffle (bool): 是否在每个 epoch 打乱数据顺序，默认为 True
        pad_with_last_sample (bool): 是否对最后一个不完整的 batch 用末尾样本重复填充，
            保证每个 batch 的大小一致，默认为 False

    Returns:
        tuple: 包含三个 DataLoader 的元组：
            - train_dataloader: 训练集 DataLoader，使用 Batch 类聚合数据
            - eval_dataloader: 验证集 DataLoader
            - test_dataloader: 测试集 DataLoader（不进行 shuffle）
    """
    if pad_with_last_sample:
        # 对训练集、验证集、测试集分别进行末尾样本补齐
        num_padding = (batch_size - (len(train_data) % batch_size)) % batch_size
        data_padding = np.repeat(train_data[-1:], num_padding, axis=0)  # 重复最后一个样本
        train_data = np.concatenate([train_data, data_padding], axis=0)
        num_padding = (batch_size - (len(eval_data) % batch_size)) % batch_size
        data_padding = np.repeat(eval_data[-1:], num_padding, axis=0)
        eval_data = np.concatenate([eval_data, data_padding], axis=0)
        num_padding = (batch_size - (len(test_data) % batch_size)) % batch_size
        data_padding = np.repeat(test_data[-1:], num_padding, axis=0)
        test_data = np.concatenate([test_data, data_padding], axis=0)

    # 将数据列表封装为 ListDataset，以便 DataLoader 使用
    train_dataset = ListDataset(train_data)
    eval_dataset = ListDataset(eval_data)
    test_dataset = ListDataset(test_data)

    def collator(indices):
        """
        自定义的 collate_fn，将一个 batch 的样本聚合到 Batch 对象中。
        使用深拷贝避免样本间数据互相干扰。

        Args:
            indices (list): 一个 batch 中的样本列表

        Returns:
            Batch: 聚合后的批次数据对象
        """
        batch = Batch(feature_name)
        for item in indices:
            batch.append(copy.deepcopy(item))  # 深拷贝防止数据共享导致的问题
        return batch

    # 创建训练集、验证集、测试集的 DataLoader
    train_dataloader = DataLoader(dataset=train_dataset, batch_size=batch_size,
                                  num_workers=num_workers, collate_fn=collator,
                                  shuffle=shuffle)
    eval_dataloader = DataLoader(dataset=eval_dataset, batch_size=batch_size,
                                 num_workers=num_workers, collate_fn=collator,
                                 shuffle=shuffle)
    test_dataloader = DataLoader(dataset=test_dataset, batch_size=batch_size,
                                 num_workers=num_workers, collate_fn=collator,
                                 shuffle=False)  # 测试集通常不打乱顺序
    return train_dataloader, eval_dataloader, test_dataloader


def generate_dataloader_pad(train_data, eval_data, test_data, feature_name,
                            batch_size, num_workers, pad_item=None,
                            pad_max_len=None, shuffle=True):
    """
    为变长样本创建训练、验证、测试的 DataLoader。
    使用 BatchPAD 类作为 collate_fn，支持对变长特征进行自动填充和截断。
    适用于轨迹预测等输入序列长度不一致的任务。

    Args:
        train_data (list): 训练数据列表，每个元素为一个样本
        eval_data (list): 验证数据列表，格式同 train_data
        test_data (list): 测试数据列表，格式同 train_data
        feature_name (dict): 特征名到数据类型的映射，描述输入和目标的名称与类型
        batch_size (int): 每个 batch 包含的样本数
        num_workers (int): DataLoader 的工作进程数
        pad_item (dict): 需要进行填充的特征名到填充值的映射。
            例如 {'trajectory': 0} 表示对 trajectory 特征用 0 填充。
            不在该字典中的特征不会被填充。
        pad_max_len (dict): 特征名到最大长度的映射，用于截断过长的序列。
        shuffle (bool): 是否在每个 epoch 打乱数据顺序，默认为 True

    Returns:
        tuple: 包含三个 DataLoader 的元组：
            - train_dataloader: 训练集 DataLoader，使用 BatchPAD 类聚合数据
            - eval_dataloader: 验证集 DataLoader
            - test_dataloader: 测试集 DataLoader
    """
    # 将数据列表封装为 ListDataset
    train_dataset = ListDataset(train_data)
    eval_dataset = ListDataset(eval_data)
    test_dataset = ListDataset(test_data)

    def collator(indices):
        """
        自定义的 collate_fn，将一个 batch 的样本聚合到 BatchPAD 对象中，
        并自动进行填充操作。

        Args:
            indices (list): 一个 batch 中的样本列表

        Returns:
            BatchPAD: 聚合并填充后的批次数据对象
        """
        batch = BatchPAD(feature_name, pad_item, pad_max_len)
        for item in indices:
            batch.append(copy.deepcopy(item))  # 深拷贝防止数据共享
        batch.padding()  # 对变长特征进行填充
        return batch

    # 创建训练集、验证集、测试集的 DataLoader
    train_dataloader = DataLoader(dataset=train_dataset, batch_size=batch_size,
                                  num_workers=num_workers, collate_fn=collator,
                                  shuffle=shuffle)
    eval_dataloader = DataLoader(dataset=eval_dataset, batch_size=batch_size,
                                 num_workers=num_workers, collate_fn=collator,
                                 shuffle=shuffle)
    test_dataloader = DataLoader(dataset=test_dataset, batch_size=batch_size,
                                 num_workers=num_workers, collate_fn=collator,
                                 shuffle=shuffle)
    return train_dataloader, eval_dataloader, test_dataloader
