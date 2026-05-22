"""
基于点（传感器/站点）的交通状态预测数据集模块。

本模块提供 TrafficStatePointDataset 类，继承自 TrafficStateDataset，
专门处理基于点的交通状态数据（如传感器监测数据、站点数据等）。
数据以三维数组形式存储：(时间步数, 节点数, 特征维度)。
邻接矩阵通过加载 .rel 文件或自动生成来构建。
"""

import os

from libcity.data.dataset import TrafficStateDataset


class TrafficStatePointDataset(TrafficStateDataset):
    """
    基于点的交通状态预测数据集。
    继承自 TrafficStateDataset，实现点结构数据的加载和处理方法。
    适用于传感器网络、公交站点等离散节点的交通预测场景。
    """

    def __init__(self, config):
        """
        初始化基于点的交通状态数据集。在父类初始化的基础上，
        设置点数据集专用的缓存文件名。

        Args:
            config (ConfigParser): 配置解析器对象
        """
        super().__init__(config)
        # 使用独立的缓存文件名，避免与其他数据集类型的缓存冲突
        self.cache_file_name = os.path.join('./libcity/cache/dataset_cache/',
                                            'point_based_{}.npz'.format(self.parameters_str))

    def _load_geo(self):
        """
        加载.geo文件，格式[geo_id, type, coordinates, properties(若干列)]。
        直接调用父类方法加载点（传感器/站点）的地理信息。
        """
        super()._load_geo()

    def _load_rel(self):
        """
        加载.rel文件，格式[rel_id, type, origin_id, destination_id, properties(若干列)]，
        生成 N*N 的邻接矩阵。直接调用父类方法加载关系数据并构建邻接矩阵。

        Returns:
            np.ndarray: self.adj_mx, N*N 的邻接矩阵
        """
        super()._load_rel()

    def _load_dyna(self, filename):
        """
        加载.dyna文件，格式[dyna_id, type, time, entity_id, properties(若干列)]，
        并转换为三维数组。调用父类的 _load_dyna_3d 方法。
        其中全局参数`data_col`用于指定需要加载的数据列，不设置则默认全部加载。

        Args:
            filename (str): 数据文件名，不包含后缀

        Returns:
            np.ndarray: 数据数组, 3d-array: (len_time, num_nodes, feature_dim)
        """
        return super()._load_dyna_3d(filename)

    def _add_external_information(self, df, ext_data=None):
        """
        将外部信息融合到交通状态数据中。调用父类的 _add_external_information_3d 方法，
        可增加一周中的星期几（day of week）、一天中的时刻（time of day）以及外部数据。

        Args:
            df (np.ndarray): 交通状态数据多维数组, (len_time, num_nodes, feature_dim)
            ext_data (np.ndarray): 外部数据数组

        Returns:
            np.ndarray: 融合后的数据, (len_time, num_nodes, feature_dim_plus)
        """
        return super()._add_external_information_3d(df, ext_data)

    def get_data_feature(self):
        """
        返回数据集特征字典，包含模型训练和推理所需的所有元信息。

        Returns:
            dict: 包含以下键值对：
                - scaler: 数据归一化器对象
                - adj_mx: 邻接矩阵, shape (num_nodes, num_nodes)
                - ext_dim: 外部信息的特征维度
                - num_nodes: 节点（传感器/站点）的数量
                - feature_dim: 输入数据的总特征维度（交通数据特征 + 外部信息特征）
                - output_dim: 模型输出的维度
                - num_batches: 训练集的 batch 数量
        """
        return {"scaler": self.scaler, "adj_mx": self.adj_mx, "ext_dim": self.ext_dim,
                "num_nodes": self.num_nodes, "feature_dim": self.feature_dim,
                "output_dim": self.output_dim, "num_batches": self.num_batches}
