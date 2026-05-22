"""
交通状态预测抽象模型模块。

本文件定义了交通状态预测任务的抽象基类 AbstractTrafficStateModel，
继承自 AbstractModel。所有交通状态预测模型（如交通流量、交通速度预测等）
都应继承该类，并实现 predict() 和 calculate_loss() 方法。
"""
from libcity.model.abstract_model import AbstractModel


class AbstractTrafficStateModel(AbstractModel):
    """
    交通状态预测模型的抽象基类。

    在 AbstractModel 的基础上增加了 data_feature 属性的保存，
    方便子类直接访问数据集的特征信息（如节点数、特征维度、归一化器等）。
    """

    def __init__(self, config, data_feature):
        """
        初始化交通状态预测模型。

        Args:
            config (dict): 模型的配置参数字典，包含超参数和训练设置。
            data_feature (dict): 数据集的特征信息字典，包含 num_nodes、feature_dim、
                scaler 等交通数据特有的属性。
        """
        self.data_feature = data_feature
        super().__init__(config, data_feature)

    def predict(self, batch):
        """
        对输入的一个批次数据进行交通状态预测。

        输入一个batch的数据，返回对应的预测值，一般应该是**多步预测**的结果，
        一般会调用 nn.Module 的 forward() 方法。

        Args:
            batch (Batch): 一个批次的输入数据，包含历史交通状态序列。

        Returns:
            torch.tensor: 该批次的预测结果，形状通常为 (B, T_out, N, C)，
                其中 B 为批大小，T_out 为预测步长，N 为节点数，C 为特征维度。
        """

    def calculate_loss(self, batch):
        """
        计算训练损失。

        输入一个batch的数据，返回训练过程的loss，也就是需要定义一个loss函数。
        通常会先调用 predict() 获取预测值，然后与真实值计算损失。

        Args:
            batch (Batch): 一个批次的输入数据，包含历史交通状态和未来真实标签。

        Returns:
            torch.tensor: 训练损失值，用于反向传播。
        """
