"""
抽象数据集基类模块。

本模块定义了 AbstractDataset 抽象基类，为所有数据集类提供统一的接口规范。
所有具体的数据集类（如 TrafficStateDataset、TrajectoryDataset 等）都应继承此类，
并实现 get_data() 和 get_data_feature() 两个核心方法。
"""


class AbstractDataset(object):
    """
    数据集的抽象基类，定义了数据集必须实现的接口。
    子类需要实现 __init__、get_data 和 get_data_feature 方法。
    """

    def __init__(self, config):
        """
        初始化数据集。子类必须实现此方法。

        Args:
            config (ConfigParser): 配置解析器对象，包含数据集相关的所有参数

        Raises:
            NotImplementedError: 直接实例化基类时抛出
        """
        raise NotImplementedError("Dataset not implemented")

    def get_data(self):
        """
        获取数据的 DataLoader，包括训练数据、测试数据、验证数据。
        子类必须实现此方法，完成数据加载、预处理并返回 DataLoader。

        Returns:
            tuple: 包含三个 DataLoader 的元组：
                - train_dataloader: 训练集 DataLoader
                - eval_dataloader: 验证集 DataLoader
                - test_dataloader: 测试集 DataLoader

        Raises:
            NotImplementedError: 子类未实现时抛出
        """
        raise NotImplementedError("get_data not implemented")

    def get_data_feature(self):
        """
        返回一个字典，包含数据集的相关特征信息。
        子类必须实现此方法，提供模型所需的数据集元信息（如节点数、邻接矩阵、归一化器等）。

        Returns:
            dict: 包含数据集相关特征的字典

        Raises:
            NotImplementedError: 子类未实现时抛出
        """
        raise NotImplementedError("get_data_feature not implemented")
