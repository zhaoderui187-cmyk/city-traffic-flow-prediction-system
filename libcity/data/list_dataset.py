"""
列表数据集封装模块。

本模块提供 ListDataset 类，将 Python 列表封装为 PyTorch 的 Dataset 对象，
使其能够被 DataLoader 使用。主要用于将已加载到内存中的训练/验证/测试数据列表
包装成标准的 Dataset 接口，以便配合自定义的 collate_fn 构建 DataLoader。
"""

from torch.utils.data import Dataset


class ListDataset(Dataset):
    """
    基于列表的简单数据集类，继承自 torch.utils.data.Dataset。
    将一个普通的 Python 列表包装为 PyTorch Dataset，支持按索引访问和获取长度。
    """

    def __init__(self, data):
        """
        初始化 ListDataset。

        Args:
            data (list): 数据列表，每个元素为一个样本（可以是任意类型，
                如 tuple、numpy array 等）。
        """
        self.data = data

    def __getitem__(self, index):
        """
        根据索引获取数据集中的一个样本。

        Args:
            index (int): 样本的索引

        Returns:
            对应索引位置的样本数据
        """
        return self.data[index]

    def __len__(self):
        """
        返回数据集中样本的总数。

        Returns:
            int: 数据集大小
        """
        return len(self.data)
