"""
抽象模型基类模块。

本文件定义了所有模型的顶层抽象基类 AbstractModel，继承自 PyTorch 的 nn.Module。
所有具体的预测模型（如交通流预测、交通速度预测等）都需要继承该类，
并实现 predict() 和 calculate_loss() 两个核心方法。
"""
import torch.nn as nn


class AbstractModel(nn.Module):
    """
    所有预测模型的抽象基类。

    继承自 nn.Module，要求子类必须实现 predict() 和 calculate_loss() 方法。
    该类作为整个模型框架的基础接口，确保所有模型具有一致的调用方式。
    """

    def __init__(self, config, data_feature):
        """
        初始化抽象模型。

        Args:
            config (dict): 模型的配置参数字典，包含超参数、训练设置等。
            data_feature (dict): 数据集的特征信息字典，包含节点数量、特征维度等。
        """
        nn.Module.__init__(self)

    def predict(self, batch):
        """
        对输入的一个批次数据进行预测。

        Args:
            batch (Batch): 一个批次的输入数据，通常包含特征张量和标签。

        Returns:
            torch.tensor: 该批次数据的预测结果。
        """

    def calculate_loss(self, batch):
        """
        根据输入的一个批次数据计算训练损失。

        Args:
            batch (Batch): 一个批次的输入数据，包含特征和真实标签。

        Returns:
            torch.tensor: 训练损失值，用于反向传播更新模型参数。
        """
