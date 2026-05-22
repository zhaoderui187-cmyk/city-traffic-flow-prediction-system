"""
交通状态预测数据集模块。

本模块提供 TrafficStateDataset 基类，是所有交通状态预测数据集的父类。
支持加载多种格式的交通数据文件（.dyna、.grid、.od、.gridod），
以及关系文件（.rel，邻接矩阵）和外部特征文件（.ext）。
负责数据加载、预处理、归一化、训练/验证/测试集划分以及数据缓存等核心功能。

数据处理流程：
1. 加载地理信息文件（.geo）获取节点信息
2. 加载关系文件（.rel）构建邻接矩阵
3. 加载数据文件（.dyna/.grid/.od/.gridod）获取交通状态时间序列
4. 加载外部特征文件（.ext）并融合到交通状态数据中
5. 使用滑动窗口切分输入序列（X）和输出序列（y）
6. 按比例划分训练集、验证集、测试集
7. 对数据进行归一化处理
"""

import os
import pandas as pd
import numpy as np
import datetime
from logging import getLogger

from libcity.data.dataset import AbstractDataset
from libcity.data.utils import generate_dataloader
from libcity.utils import StandardScaler, NormalScaler, NoneScaler, \
    MinMax01Scaler, MinMax11Scaler, LogScaler, ensure_dir, zero_noise, gaussian_noise


class TrafficStateDataset(AbstractDataset):
    """
    交通状态预测数据集的基类。
    默认使用`input_window`的数据预测`output_window`对应的数据，即一个X，一个y。
    一般将外部数据融合到X中共同进行预测，因此数据为[X, y]。
    默认使用`train_rate`和`eval_rate`在样本数量(num_samples)维度上直接切分训练集、测试集、验证集。
    """

    def __init__(self, config):
        """
        初始化交通状态预测数据集。从配置中读取所有参数，设置数据路径，
        构建参数字符串用于缓存文件命名，加载地理信息和邻接矩阵。

        Args:
            config (ConfigParser): 配置解析器对象，包含数据集相关的所有参数
        """
        self.config = config
        # ========== 基本参数 ==========
        self.dataset = self.config.get('dataset', '')                 # 数据集名称
        self.batch_size = self.config.get('batch_size', 64)           # 批次大小
        self.cache_dataset = self.config.get('cache_dataset', True)   # 是否缓存数据集
        self.num_workers = self.config.get('num_workers', 0)          # DataLoader 工作进程数
        self.pad_with_last_sample = self.config.get('pad_with_last_sample', True)  # 是否用末尾样本补齐
        # ========== 数据集划分比例 ==========
        self.train_rate = self.config.get('train_rate', 0.7)          # 训练集占比
        self.eval_rate = self.config.get('eval_rate', 0.1)            # 验证集占比（测试集 = 1 - train_rate - eval_rate）
        # ========== 归一化参数 ==========
        self.scaler_type = self.config.get('scaler', 'none')          # 数据归一化方法
        self.ext_scaler_type = self.config.get('ext_scaler', 'none')  # 外部数据归一化方法
        # ========== 外部信息参数 ==========
        self.load_external = self.config.get('load_external', False)   # 是否加载外部数据
        self.normal_external = self.config.get('normal_external', False)  # 是否对外部数据归一化
        self.add_time_in_day = self.config.get('add_time_in_day', False)  # 是否加入"一天中的时刻"特征
        self.add_day_in_week = self.config.get('add_day_in_week', False)  # 是否加入"一周中的星期几"特征
        # ========== 滑动窗口参数 ==========
        self.input_window = self.config.get('input_window', 12)        # 输入时间窗口长度（历史时间步数）
        self.output_window = self.config.get('output_window', 12)      # 输出时间窗口长度（预测时间步数）
        # ========== 鲁棒性测试参数 ==========
        self.robustness_test = self.config.get('robustness_test', False)  # 是否进行鲁棒性测试
        self.disturb_rate = self.config.get('disturb_rate', 0.5)       # 扰动比例
        self.noise_type = self.config.get('noise_type', 'none')        # 噪声类型（'zero' 或 'gaussian'）
        self.noise_mean = self.config.get('noise_mean', [0])           # 高斯噪声均值
        self.noise_SD = self.config.get('noise_SD', [0])               # 高斯噪声标准差
        # ========== 缓存相关 ==========
        # 根据关键参数生成参数字符串，用于唯一标识缓存文件
        self.parameters_str = \
            str(self.dataset) + '_' + str(self.input_window) + '_' + str(self.output_window) + '_' \
            + str(self.train_rate) + '_' + str(self.eval_rate) + '_' + str(self.scaler_type) + '_' \
            + str(self.batch_size) + '_' + str(self.load_external) + '_' + str(self.add_time_in_day) + '_' \
            + str(self.add_day_in_week) + '_' + str(self.pad_with_last_sample)
        self.cache_file_name = os.path.join('./libcity/cache/dataset_cache/',
                                            'traffic_state_{}.npz'.format(self.parameters_str))
        self.cache_file_folder = './libcity/cache/dataset_cache/'
        ensure_dir(self.cache_file_folder)  # 确保缓存目录存在
        # ========== 数据路径 ==========
        self.data_path = './raw_data/' + self.dataset + '/'
        if not os.path.exists(self.data_path):
            raise ValueError("Dataset {} not exist! Please ensure the path "
                             "'./raw_data/{}/' exist!".format(self.dataset, self.dataset))
        # ========== 数据集文件配置 ==========
        self.weight_col = self.config.get('weight_col', '')            # .rel 文件中权重列名
        self.data_col = self.config.get('data_col', '')                # 数据文件中需要加载的列名
        self.ext_col = self.config.get('ext_col', '')                  # 外部特征文件中需要加载的列名
        self.geo_file = self.config.get('geo_file', self.dataset)      # .geo 文件名
        self.rel_file = self.config.get('rel_file', self.dataset)      # .rel 文件名
        self.data_files = self.config.get('data_files', self.dataset)  # 数据文件名（支持多文件）
        self.ext_file = self.config.get('ext_file', self.dataset)      # .ext 文件名
        self.output_dim = self.config.get('output_dim', 1)             # 输出特征维度
        self.time_intervals = self.config.get('time_intervals', 300)   # 时间间隔（秒）
        # ========== 邻接矩阵参数 ==========
        self.init_weight_inf_or_zero = self.config.get('init_weight_inf_or_zero', 'inf')  # 邻接矩阵初始化值
        self.set_weight_link_or_dist = self.config.get('set_weight_link_or_dist', 'dist')  # 权重类型：距离或邻接
        self.bidir_adj_mx = self.config.get('bidir_adj_mx', False)     # 是否构建无向图（双向邻接矩阵）
        self.calculate_weight_adj = self.config.get('calculate_weight_adj', False)  # 是否使用高斯核计算权重
        self.weight_adj_epsilon = self.config.get('weight_adj_epsilon', 0.1)  # 高斯核稀疏化阈值
        self.distance_inverse = self.config.get('distance_inverse', False)    # 是否对距离取倒数作为权重

        # ========== 初始化内部状态 ==========
        self.data = None
        self.feature_name = {'X': 'float', 'y': 'float'}  # 此类的输入只有 X（历史数据）和 y（预测目标）
        self.adj_mx = None       # 邻接矩阵
        self.scaler = None       # 数据归一化器
        self.ext_scaler = None   # 外部数据归一化器
        self.feature_dim = 0     # 特征维度（包含外部信息）
        self.ext_dim = 0         # 外部信息维度
        self.num_nodes = 0       # 节点数量
        self.num_batches = 0     # 训练集 batch 数量
        self._logger = getLogger()
        # 加载地理信息文件和邻接矩阵
        if os.path.exists(self.data_path + self.geo_file + '.geo'):
            self._load_geo()
        else:
            raise ValueError('Not found .geo file!')
        if os.path.exists(self.data_path + self.rel_file + '.rel'):  # .rel 文件不是必需的
            self._load_rel()
        else:
            # 无 .rel 文件时，初始化为全零邻接矩阵
            self.adj_mx = np.zeros((len(self.geo_ids), len(self.geo_ids)), dtype=np.float32)

    def _load_geo(self):
        """
        加载.geo文件，格式[geo_id, type, coordinates, properties(若干列)]。
        解析地理实体信息，建立 geo_id 与内部索引的双向映射关系。
        """
        geofile = pd.read_csv(self.data_path + self.geo_file + '.geo')
        self.geo_ids = list(geofile['geo_id'])  # 所有地理实体的 ID 列表
        self.num_nodes = len(self.geo_ids)       # 节点总数
        self.geo_to_ind = {}  # geo_id -> 内部索引 的映射
        self.ind_to_geo = {}  # 内部索引 -> geo_id 的映射
        for index, idx in enumerate(self.geo_ids):
            self.geo_to_ind[idx] = index
            self.ind_to_geo[index] = idx
        self._logger.info("Loaded file " + self.geo_file + '.geo' + ', num_nodes=' + str(len(self.geo_ids)))

    def _load_grid_geo(self):
        """
        加载.geo文件，格式[geo_id, type, coordinates, row_id, column_id, properties(若干列)]。
        适用于网格结构数据，额外建立 geo_id 到网格行列坐标的映射。
        """
        geofile = pd.read_csv(self.data_path + self.geo_file + '.geo')
        self.geo_ids = list(geofile['geo_id'])
        self.num_nodes = len(self.geo_ids)
        self.geo_to_ind = {}   # geo_id -> 内部索引
        self.geo_to_rc = {}    # geo_id -> [row_id, column_id] 网格坐标映射
        for index, idx in enumerate(self.geo_ids):
            self.geo_to_ind[idx] = index
        for i in range(geofile.shape[0]):
            self.geo_to_rc[geofile['geo_id'][i]] = [geofile['row_id'][i], geofile['column_id'][i]]
        self.len_row = max(list(geofile['row_id'])) + 1       # 网格行数
        self.len_column = max(list(geofile['column_id'])) + 1  # 网格列数
        self._logger.info("Loaded file " + self.geo_file + '.geo' + ', num_grids=' + str(len(self.geo_ids))
                          + ', grid_size=' + str((self.len_row, self.len_column)))

    def _load_rel(self):
        """
        加载.rel文件，格式[rel_id, type, origin_id, destination_id, properties(若干列)],
        生成 N*N 的邻接矩阵，计算逻辑如下：
        (1) 权重所对应的列名用全局参数`weight_col`来指定,
        (2) 若没有指定该参数,
            (2.1) rel只有4列，则认为rel中的每一行代表一条邻接边，权重为1。其余边权重为0，代表不邻接。
            (2.2) rel只有5列，则默认最后一列为`weight_col`
            (2.3) 否则报错
        (3) 根据得到的权重列`weight_col`计算邻接矩阵
            (3.1) 参数`bidir_adj_mx`=True代表构造无向图，=False为有向图
            (3.2) 参数`set_weight_link_or_dist`为`link`代表构造01矩阵，为`dist`代表构造权重矩阵（非01）
            (3.3) 参数`init_weight_inf_or_zero`为`zero`代表矩阵初始化为全0，`inf`代表矩阵初始化成全inf，
                  初始化值也就是rel文件中不存在的边的权值
            (3.4) 参数`calculate_weight_adj`=True表示对权重矩阵应用带阈值的高斯核函数进行稀疏化，
                  对01矩阵不做处理，=False不进行稀疏化，
                  修改函数self._calculate_adjacency_matrix()可以构造其他方法替换全阈值高斯核的稀疏化方法

        Returns:
            np.ndarray: self.adj_mx, N*N 的邻接矩阵
        """
        relfile = pd.read_csv(self.data_path + self.rel_file + '.rel')
        self._logger.info('set_weight_link_or_dist: {}'.format(self.set_weight_link_or_dist))
        self._logger.info('init_weight_inf_or_zero: {}'.format(self.init_weight_inf_or_zero))
        # ===== 步骤1: 确定权重列 =====
        if self.weight_col != '':  # 用户显式指定了权重列名
            if isinstance(self.weight_col, list):
                if len(self.weight_col) != 1:
                    raise ValueError('`weight_col` parameter must be only one column!')
                self.weight_col = self.weight_col[0]
            self.distance_df = relfile[~relfile[self.weight_col].isna()][[
                'origin_id', 'destination_id', self.weight_col]]
        else:
            if len(relfile.columns) > 5 or len(relfile.columns) < 4:  # properties 不只一列且未指定 weight_col，报错
                raise ValueError("Don't know which column to be loaded! Please set `weight_col` parameter!")
            elif len(relfile.columns) == 4:  # 4列说明没有 properties 列，存在即相邻，权重为1
                self.calculate_weight_adj = False
                self.set_weight_link_or_dist = 'link'
                self.init_weight_inf_or_zero = 'zero'
                self.distance_df = relfile[['origin_id', 'destination_id']]
            else:  # len(relfile.columns) == 5，properties 只有一列，默认最后一列作为权重列
                self.weight_col = relfile.columns[-1]
                self.distance_df = relfile[~relfile[self.weight_col].isna()][[
                    'origin_id', 'destination_id', self.weight_col]]
        # ===== 步骤2: 将关系数据转换为邻接矩阵 =====
        self.adj_mx = np.zeros((len(self.geo_ids), len(self.geo_ids)), dtype=np.float32)
        if self.init_weight_inf_or_zero.lower() == 'inf' and self.set_weight_link_or_dist.lower() != 'link':
            self.adj_mx[:] = np.inf  # 将不存在的边的权值初始化为无穷大
        for row in self.distance_df.values:
            if row[0] not in self.geo_to_ind or row[1] not in self.geo_to_ind:
                continue  # 跳过不在地理信息文件中定义的节点
            if self.set_weight_link_or_dist.lower() == 'dist':  # 保留原始距离数值作为权重
                self.adj_mx[self.geo_to_ind[row[0]], self.geo_to_ind[row[1]]] = row[2]
                if self.bidir_adj_mx:  # 无向图，对称设置
                    self.adj_mx[self.geo_to_ind[row[1]], self.geo_to_ind[row[0]]] = row[2]
            else:  # 'link' 模式，只保留01邻接关系
                self.adj_mx[self.geo_to_ind[row[0]], self.geo_to_ind[row[1]]] = 1
                if self.bidir_adj_mx:  # 无向图，对称设置
                    self.adj_mx[self.geo_to_ind[row[1]], self.geo_to_ind[row[0]]] = 1
        self._logger.info("Loaded file " + self.rel_file + '.rel, shape=' + str(self.adj_mx.shape))
        # ===== 步骤3: 对权重矩阵进行后处理 =====
        if self.distance_inverse and self.set_weight_link_or_dist.lower() != 'link':
            self._distance_inverse()       # 距离取倒数
        elif self.calculate_weight_adj and self.set_weight_link_or_dist.lower() != 'link':
            self._calculate_adjacency_matrix()  # 使用高斯核稀疏化

    def _load_grid_rel(self):
        """
        根据网格结构构建邻接矩阵，一个格子与它周围的8个格子邻接（包括对角线方向）。
        适用于网格化的交通数据（如城市流量网格图）。

        Returns:
            np.ndarray: self.adj_mx, N*N 的邻接矩阵（01矩阵）
        """
        self.adj_mx = np.zeros((len(self.geo_ids), len(self.geo_ids)), dtype=np.float32)
        # 8个方向的偏移量：上、下、左、右、左上、右上、左下、右下
        dirs = [[0, 1], [1, 0], [-1, 0], [0, -1], [1, 1], [1, -1], [-1, 1], [-1, -1]]
        for i in range(self.len_row):
            for j in range(self.len_column):
                index = i * self.len_column + j  # 当前网格的 grid_id
                for d in dirs:
                    nei_i = i + d[0]  # 邻居格子的行号
                    nei_j = j + d[1]  # 邻居格子的列号
                    if nei_i >= 0 and nei_i < self.len_row and nei_j >= 0 and nei_j < self.len_column:
                        nei_index = nei_i * self.len_column + nei_j  # 邻居格子的 grid_id
                        self.adj_mx[index][nei_index] = 1  # 设置双向邻接关系
                        self.adj_mx[nei_index][index] = 1
        self._logger.info("Generate grid rel file, shape=" + str(self.adj_mx.shape))

    def _calculate_adjacency_matrix(self):
        """
        使用带有阈值的高斯核计算邻接矩阵的权重，实现稀疏化处理。
        如果有其他的计算方法，可以覆盖这个函数。
        公式为：$ w_{ij} = \exp \left(- \frac{d_{ij}^{2}}{\sigma^{2}} \right) $，$\sigma$ 是标准差,
        小于阈值`weight_adj_epsilon`的值设为0：$ w_{ij}[w_{ij}<\epsilon]=0 $

        Returns:
            np.ndarray: self.adj_mx, N*N 的权重邻接矩阵
        """
        self._logger.info("Start Calculate the weight by Gauss kernel!")
        distances = self.adj_mx[~np.isinf(self.adj_mx)].flatten()  # 排除无穷大值后计算标准差
        std = distances.std()  # 距离的标准差，作为高斯核的带宽参数
        self.adj_mx = np.exp(-np.square(self.adj_mx / std))  # 应用高斯核函数
        self.adj_mx[self.adj_mx < self.weight_adj_epsilon] = 0  # 低于阈值的权重置零，实现稀疏化

    def _distance_inverse(self):
        """
        将邻接矩阵的权重设为距离的倒数（距离越近权重越大），
        并将对角线元素（自身到自身的距离）设为 1。
        """
        self._logger.info("Start Calculate the weight by _distance_inverse!")
        self.adj_mx = 1 / self.adj_mx  # 距离取倒数
        self.adj_mx[np.isinf(self.adj_mx)] = 1  # 原来为0的位置（对角线）取倒数后为无穷大，设为1

    def _load_dyna(self, filename):
        """
        加载数据文件（.dyna/.grid/.od/.gridod）。子类必须实现这个方法来指定如何加载数据文件，
        返回对应的多维数据。框架已提供5个实现好的方法用于加载上述几类文件，并转换成不同形状的数组：
        `_load_dyna_3d` / `_load_grid_3d` / `_load_grid_4d` / `_load_grid_od_4d` / `_load_grid_od_6d`

        Args:
            filename (str): 数据文件名，不包含后缀

        Returns:
            np.ndarray: 数据数组，具体形状取决于子类的实现

        Raises:
            NotImplementedError: 子类未实现此方法时抛出
        """
        raise NotImplementedError('Please implement the function `_load_dyna()`.')

    def _load_dyna_3d(self, filename):
        """
        加载.dyna文件，格式[dyna_id, type, time, entity_id, properties(若干列)]，
        并将数据转换为三维数组。.geo文件中的id顺序应与.dyna中一致。
        其中全局参数`data_col`用于指定需要加载的数据列，不设置则默认全部加载。

        Args:
            filename (str): 数据文件名，不包含后缀

        Returns:
            np.ndarray: 数据数组, 3d-array: (len_time, num_nodes, feature_dim)
        """
        # 加载数据集
        self._logger.info("Loading file " + filename + '.dyna')
        dynafile = pd.read_csv(self.data_path + filename + '.dyna')
        if self.data_col != '':  # 根据指定的列加载数据集
            if isinstance(self.data_col, list):
                data_col = self.data_col.copy()
            else:  # 字符串转为列表
                data_col = [self.data_col].copy()
            data_col.insert(0, 'time')        # time 列始终需要
            data_col.insert(1, 'entity_id')    # entity_id 列始终需要
            dynafile = dynafile[data_col]
        else:  # 不指定则加载所有列
            dynafile = dynafile[dynafile.columns[2:]]  # 跳过 dyna_id 和 type 列，从 time 列开始
        # 提取时间序列
        self.timesolts = list(dynafile['time'][:int(dynafile.shape[0] / len(self.geo_ids))])
        self.idx_of_timesolts = dict()
        if not dynafile['time'].isna().any():  # 时间列没有空值时进行格式处理
            self.timesolts = list(map(lambda x: x.replace('T', ' ').replace('Z', ''), self.timesolts))
            self.timesolts = np.array(self.timesolts, dtype='datetime64[ns]')
            for idx, _ts in enumerate(self.timesolts):
                self.idx_of_timesolts[_ts] = idx  # 建立时间戳到索引的映射
        # 转为三维数组：原始数据为 (num_nodes, len_time, feature_dim)，转置为 (len_time, num_nodes, feature_dim)
        feature_dim = len(dynafile.columns) - 2  # 减去 time 和 entity_id 两列
        df = dynafile[dynafile.columns[-feature_dim:]]  # 取出特征数据列
        len_time = len(self.timesolts)
        data = []
        for i in range(0, df.shape[0], len_time):
            data.append(df[i:i + len_time].values)  # 每 len_time 行为一个节点的完整时间序列
        data = np.array(data, dtype=np.float)  # (len(self.geo_ids), len_time, feature_dim)
        data = data.swapaxes(0, 1)  # 转换为 (len_time, len(self.geo_ids), feature_dim)
        self._logger.info("Loaded file " + filename + '.dyna' + ', shape=' + str(data.shape))
        return data

    def _load_grid_3d(self, filename):
        """
        加载.grid文件，格式[dyna_id, type, time, row_id, column_id, properties(若干列)],
        .geo文件中的id顺序应该跟.dyna中一致,
        其中全局参数`data_col`用于指定需要加载的数据的列，不设置则默认全部加载,

        Args:
            filename(str): 数据文件名，不包含后缀

        Returns:
            np.ndarray: 数据数组, 3d-array: (len_time, num_grids, feature_dim)
        """
        # 加载数据集
        self._logger.info("Loading file " + filename + '.grid')
        gridfile = pd.read_csv(self.data_path + filename + '.grid')
        if self.data_col != '':  # 根据指定的列加载数据集
            if isinstance(self.data_col, list):
                data_col = self.data_col.copy()
            else:  # str
                data_col = [self.data_col].copy()
            data_col.insert(0, 'time')
            data_col.insert(1, 'row_id')
            data_col.insert(2, 'column_id')
            gridfile = gridfile[data_col]
        else:  # 不指定则加载所有列
            gridfile = gridfile[gridfile.columns[2:]]  # 从time列开始所有列
        # 求时间序列
        self.timesolts = list(gridfile['time'][:int(gridfile.shape[0] / len(self.geo_ids))])
        self.idx_of_timesolts = dict()
        if not gridfile['time'].isna().any():  # 时间没有空值
            self.timesolts = list(map(lambda x: x.replace('T', ' ').replace('Z', ''), self.timesolts))
            self.timesolts = np.array(self.timesolts, dtype='datetime64[ns]')
            for idx, _ts in enumerate(self.timesolts):
                self.idx_of_timesolts[_ts] = idx
        # 转3-d数组
        feature_dim = len(gridfile.columns) - 3
        df = gridfile[gridfile.columns[-feature_dim:]]
        len_time = len(self.timesolts)
        data = []
        for i in range(0, df.shape[0], len_time):
            data.append(df[i:i + len_time].values)
        data = np.array(data, dtype=np.float)  # (len(self.geo_ids), len_time, feature_dim)
        data = data.swapaxes(0, 1)  # (len_time, len(self.geo_ids), feature_dim)
        self._logger.info("Loaded file " + filename + '.grid' + ', shape=' + str(data.shape))
        return data

    def _load_grid_4d(self, filename):
        """
        加载.grid文件，格式[dyna_id, type, time, row_id, column_id, properties(若干列)],
        .geo文件中的id顺序应该跟.dyna中一致,
        其中全局参数`data_col`用于指定需要加载的数据的列，不设置则默认全部加载

        Args:
            filename(str): 数据文件名，不包含后缀

        Returns:
            np.ndarray: 数据数组, 4d-array: (len_time, len_row, len_column, feature_dim)
        """
        # 加载数据集
        self._logger.info("Loading file " + filename + '.grid')
        gridfile = pd.read_csv(self.data_path + filename + '.grid')
        if self.data_col != '':  # 根据指定的列加载数据集
            if isinstance(self.data_col, list):
                data_col = self.data_col.copy()
            else:  # str
                data_col = [self.data_col].copy()
            data_col.insert(0, 'time')
            data_col.insert(1, 'row_id')
            data_col.insert(2, 'column_id')
            gridfile = gridfile[data_col]
        else:  # 不指定则加载所有列
            gridfile = gridfile[gridfile.columns[2:]]  # 从time列开始所有列
        # 求时间序列
        self.timesolts = list(gridfile['time'][:int(gridfile.shape[0] / len(self.geo_ids))])
        self.idx_of_timesolts = dict()
        if not gridfile['time'].isna().any():  # 时间没有空值
            self.timesolts = list(map(lambda x: x.replace('T', ' ').replace('Z', ''), self.timesolts))
            self.timesolts = np.array(self.timesolts, dtype='datetime64[ns]')
            for idx, _ts in enumerate(self.timesolts):
                self.idx_of_timesolts[_ts] = idx
        # 转4-d数组
        feature_dim = len(gridfile.columns) - 3
        df = gridfile[gridfile.columns[-feature_dim:]]
        len_time = len(self.timesolts)
        data = []
        for i in range(self.len_row):
            tmp = []
            for j in range(self.len_column):
                index = (i * self.len_column + j) * len_time
                tmp.append(df[index:index + len_time].values)
            data.append(tmp)
        data = np.array(data, dtype=np.float)  # (len_row, len_column, len_time, feature_dim)
        data = data.swapaxes(2, 0).swapaxes(1, 2)  # (len_time, len_row, len_column, feature_dim)
        self._logger.info("Loaded file " + filename + '.grid' + ', shape=' + str(data.shape))
        return data

    def _load_od_4d(self, filename):
        """
        加载.od文件，格式[dyna_id, type, time, origin_id, destination_id properties(若干列)],
        .geo文件中的id顺序应该跟.dyna中一致,
        其中全局参数`data_col`用于指定需要加载的数据的列，不设置则默认全部加载

        Args:
            filename(str): 数据文件名，不包含后缀

        Returns:
            np.ndarray: 数据数组, 4d-array: (len_time, len_row, len_column, feature_dim)
        """
        self._logger.info("Loading file " + filename + '.od')
        odfile = pd.read_csv(self.data_path + filename + '.od')
        if self.data_col != '':  # 根据指定的列加载数据集
            if isinstance(self.data_col, list):
                data_col = self.data_col.copy()
            else:  # str
                data_col = [self.data_col].copy()
            data_col.insert(0, 'time')
            data_col.insert(1, 'origin_id')
            data_col.insert(2, 'destination_id')
            odfile = odfile[data_col]
        else:  # 不指定则加载所有列
            odfile = odfile[odfile.columns[2:]]  # 从time列开始所有列
        # 求时间序列
        self.timesolts = list(odfile['time'][:int(odfile.shape[0] / self.num_nodes / self.num_nodes)])
        self.idx_of_timesolts = dict()
        if not odfile['time'].isna().any():  # 时间没有空值
            self.timesolts = list(map(lambda x: x.replace('T', ' ').replace('Z', ''), self.timesolts))
            self.timesolts = np.array(self.timesolts, dtype='datetime64[ns]')
            for idx, _ts in enumerate(self.timesolts):
                self.idx_of_timesolts[_ts] = idx

        feature_dim = len(odfile.columns) - 3
        df = odfile[odfile.columns[-feature_dim:]]
        len_time = len(self.timesolts)
        data = np.zeros((self.num_nodes, self.num_nodes, len_time, feature_dim))
        for i in range(self.num_nodes):
            origin_index = i * len_time * self.num_nodes  # 每个起点占据len_t*n行
            for j in range(self.num_nodes):
                destination_index = j * len_time  # 每个终点占据len_t行
                index = origin_index + destination_index
                data[i][j] = df[index:index + len_time].values
        data = data.transpose((2, 0, 1, 3))  # (len_time, num_nodes, num_nodes, feature_dim)
        self._logger.info("Loaded file " + filename + '.od' + ', shape=' + str(data.shape))
        return data

    def _load_grid_od_4d(self, filename):
        """
        加载.gridod文件，格式[dyna_id, type, time, origin_row_id, origin_column_id,
        destination_row_id, destination_column_id, properties(若干列)],
        .geo文件中的id顺序应该跟.dyna中一致,
        其中全局参数`data_col`用于指定需要加载的数据的列，不设置则默认全部加载

        Args:
            filename(str): 数据文件名，不包含后缀

        Returns:
            np.ndarray: 数据数组, 4d-array: (len_time, num_grids, num_grids, feature_dim)
        """
        # 加载数据集
        self._logger.info("Loading file " + filename + '.gridod')
        gridodfile = pd.read_csv(self.data_path + filename + '.gridod')
        if self.data_col != '':  # 根据指定的列加载数据集
            if isinstance(self.data_col, list):
                data_col = self.data_col.copy()
            else:  # str
                data_col = [self.data_col].copy()
            data_col.insert(0, 'time')
            data_col.insert(1, 'origin_row_id')
            data_col.insert(2, 'origin_column_id')
            data_col.insert(3, 'destination_row_id')
            data_col.insert(4, 'destination_column_id')
            gridodfile = gridodfile[data_col]
        else:  # 不指定则加载所有列
            gridodfile = gridodfile[gridodfile.columns[2:]]  # 从time列开始所有列
        # 求时间序列
        self.timesolts = list(gridodfile['time'][:int(gridodfile.shape[0] / len(self.geo_ids) / len(self.geo_ids))])
        self.idx_of_timesolts = dict()
        if not gridodfile['time'].isna().any():  # 时间没有空值
            self.timesolts = list(map(lambda x: x.replace('T', ' ').replace('Z', ''), self.timesolts))
            self.timesolts = np.array(self.timesolts, dtype='datetime64[ns]')
            for idx, _ts in enumerate(self.timesolts):
                self.idx_of_timesolts[_ts] = idx
        # 转4-d数组
        feature_dim = len(gridodfile.columns) - 5
        df = gridodfile[gridodfile.columns[-feature_dim:]]
        len_time = len(self.timesolts)
        data = np.zeros((len(self.geo_ids), len(self.geo_ids), len_time, feature_dim))
        for oi in range(self.len_row):
            for oj in range(self.len_column):
                origin_index = (oi * self.len_column + oj) * len_time * len(self.geo_ids)  # 每个起点占据len_t*n行
                for di in range(self.len_row):
                    for dj in range(self.len_column):
                        destination_index = (di * self.len_column + dj) * len_time  # 每个终点占据len_t行
                        index = origin_index + destination_index
                        # print(index, index + len_time)
                        # print((oi, oj), (di, dj))
                        # print(oi * self.len_column + oj, di * self.len_column + dj)
                        data[oi * self.len_column + oj][di * self.len_column + dj] = df[index:index + len_time].values
        data = data.transpose((2, 0, 1, 3))  # (len_time, num_grids, num_grids, feature_dim)
        self._logger.info("Loaded file " + filename + '.gridod' + ', shape=' + str(data.shape))
        return data

    def _load_grid_od_6d(self, filename):
        """
        加载.gridod文件，格式[dyna_id, type, time, origin_row_id, origin_column_id,
        destination_row_id, destination_column_id, properties(若干列)],
        .geo文件中的id顺序应该跟.dyna中一致,
        其中全局参数`data_col`用于指定需要加载的数据的列，不设置则默认全部加载

        Args:
            filename(str): 数据文件名，不包含后缀

        Returns:
            np.ndarray: 数据数组, 6d-array: (len_time, len_row, len_column, len_row, len_column, feature_dim)
        """
        # 加载数据集
        self._logger.info("Loading file " + filename + '.gridod')
        gridodfile = pd.read_csv(self.data_path + filename + '.gridod')
        if self.data_col != '':  # 根据指定的列加载数据集
            if isinstance(self.data_col, list):
                data_col = self.data_col.copy()
            else:  # str
                data_col = [self.data_col].copy()
            data_col.insert(0, 'time')
            data_col.insert(1, 'origin_row_id')
            data_col.insert(2, 'origin_column_id')
            data_col.insert(3, 'destination_row_id')
            data_col.insert(4, 'destination_column_id')
            gridodfile = gridodfile[data_col]
        else:  # 不指定则加载所有列
            gridodfile = gridodfile[gridodfile.columns[2:]]  # 从time列开始所有列
        # 求时间序列
        self.timesolts = list(gridodfile['time'][:int(gridodfile.shape[0] / len(self.geo_ids) / len(self.geo_ids))])
        self.idx_of_timesolts = dict()
        if not gridodfile['time'].isna().any():  # 时间没有空值
            self.timesolts = list(map(lambda x: x.replace('T', ' ').replace('Z', ''), self.timesolts))
            self.timesolts = np.array(self.timesolts, dtype='datetime64[ns]')
            for idx, _ts in enumerate(self.timesolts):
                self.idx_of_timesolts[_ts] = idx
        # 转6-d数组
        feature_dim = len(gridodfile.columns) - 5
        df = gridodfile[gridodfile.columns[-feature_dim:]]
        len_time = len(self.timesolts)
        data = np.zeros((self.len_row, self.len_column, self.len_row, self.len_column, len_time, feature_dim))
        for oi in range(self.len_row):
            for oj in range(self.len_column):
                origin_index = (oi * self.len_column + oj) * len_time * len(self.geo_ids)  # 每个起点占据len_t*n行
                for di in range(self.len_row):
                    for dj in range(self.len_column):
                        destination_index = (di * self.len_column + dj) * len_time  # 每个终点占据len_t行
                        index = origin_index + destination_index
                        # print(index, index + len_time)
                        data[oi][oj][di][dj] = df[index:index + len_time].values
        data = data.transpose((4, 0, 1, 2, 3, 5))  # (len_time, len_row, len_column, len_row, len_column, feature_dim)
        self._logger.info("Loaded file " + filename + '.gridod' + ', shape=' + str(data.shape))
        return data

    def _load_ext(self):
        """
        加载.ext文件，格式[ext_id, time, properties(若干列)],
        其中全局参数`ext_col`用于指定需要加载的数据的列，不设置则默认全部加载

        Returns:
            np.ndarray: 外部数据数组，shape: (timeslots, ext_dim)
        """
        # 加载数据集
        extfile = pd.read_csv(self.data_path + self.ext_file + '.ext')
        if self.ext_col != '':  # 根据指定的列加载数据集
            if isinstance(self.ext_col, list):
                ext_col = self.ext_col.copy()
            else:  # str
                ext_col = [self.ext_col].copy()
            ext_col.insert(0, 'time')
            extfile = extfile[ext_col]
        else:  # 不指定则加载所有列
            extfile = extfile[extfile.columns[1:]]  # 从time列开始所有列
        # 求时间序列
        self.ext_timesolts = extfile['time']
        self.idx_of_ext_timesolts = dict()
        if not extfile['time'].isna().any():  # 时间没有空值
            self.ext_timesolts = list(map(lambda x: x.replace('T', ' ').replace('Z', ''), self.ext_timesolts))
            self.ext_timesolts = np.array(self.ext_timesolts, dtype='datetime64[ns]')
            for idx, _ts in enumerate(self.ext_timesolts):
                self.idx_of_ext_timesolts[_ts] = idx
        # 求外部特征数组
        feature_dim = len(extfile.columns) - 1
        df = extfile[extfile.columns[-feature_dim:]].values
        self._logger.info("Loaded file " + self.ext_file + '.ext' + ', shape=' + str(df.shape))
        return df

    def _add_external_information(self, df, ext_data=None):
        """
        将外部数据和原始交通状态数据结合到高维数组中，子类必须实现这个方法来指定如何融合外部数据和交通状态数据,
        如果不想加外部数据，可以把交通状态数据`df`直接返回,
        提供3个实现好的方法适用于不同形状的交通状态数据跟外部数据结合:
        `_add_external_information_3d`/`_add_external_information_4d`/`_add_external_information_6d`

        Args:
            df(np.ndarray): 交通状态数据多维数组
            ext_data(np.ndarray): 外部数据

        Returns:
            np.ndarray: 融合后的外部数据和交通状态数据
        """
        raise NotImplementedError('Please implement the function `_add_external_information()`.')

    def _add_external_information_3d(self, df, ext_data=None):
        """
        增加外部信息（一周中的星期几/day of week，一天中的某个时刻/time of day，外部数据）

        Args:
            df(np.ndarray): 交通状态数据多维数组, (len_time, num_nodes, feature_dim)
            ext_data(np.ndarray): 外部数据

        Returns:
            np.ndarray: 融合后的外部数据和交通状态数据, (len_time, num_nodes, feature_dim_plus)
        """
        num_samples, num_nodes, feature_dim = df.shape
        is_time_nan = np.isnan(self.timesolts).any()
        data_list = [df]
        if self.add_time_in_day and not is_time_nan:
            time_ind = (self.timesolts - self.timesolts.astype("datetime64[D]")) / np.timedelta64(1, "D")
            time_in_day = np.tile(time_ind, [1, num_nodes, 1]).transpose((2, 1, 0))
            data_list.append(time_in_day)
        if self.add_day_in_week and not is_time_nan:
            dayofweek = []
            for day in self.timesolts.astype("datetime64[D]"):
                dayofweek.append(datetime.datetime.strptime(str(day), '%Y-%m-%d').weekday())
            day_in_week = np.zeros(shape=(num_samples, num_nodes, 7))
            day_in_week[np.arange(num_samples), :, dayofweek] = 1
            data_list.append(day_in_week)
        # 外部数据集
        if ext_data is not None:
            if not is_time_nan:
                indexs = []
                for ts in self.timesolts:
                    ts_index = self.idx_of_ext_timesolts[ts]
                    indexs.append(ts_index)
                select_data = ext_data[indexs]  # T * ext_dim 选出所需要的时间步的数据
                for i in range(select_data.shape[1]):
                    data_ind = select_data[:, i]
                    data_ind = np.tile(data_ind, [1, num_nodes, 1]).transpose((2, 1, 0))
                    data_list.append(data_ind)
            else:  # 没有给出具体的时间戳，只有外部数据跟原数据等长才能默认对接到一起
                if ext_data.shape[0] == df.shape[0]:
                    select_data = ext_data  # T * ext_dim
                    for i in range(select_data.shape[1]):
                        data_ind = select_data[:, i]
                        data_ind = np.tile(data_ind, [1, num_nodes, 1]).transpose((2, 1, 0))
                        data_list.append(data_ind)
        data = np.concatenate(data_list, axis=-1)
        return data

    def _add_external_information_4d(self, df, ext_data=None):
        """
        增加外部信息（一周中的星期几/day of week，一天中的某个时刻/time of day，外部数据）

        Args:
            df(np.ndarray): 交通状态数据多维数组, (len_time, len_row, len_column, feature_dim)
            ext_data(np.ndarray): 外部数据

        Returns:
            np.ndarray: 融合后的外部数据和交通状态数据, (len_time, len_row, len_column, feature_dim_plus)
        """
        num_samples, len_row, len_column, feature_dim = df.shape
        is_time_nan = np.isnan(self.timesolts).any()
        data_list = [df]
        if self.add_time_in_day and not is_time_nan:
            time_ind = (self.timesolts - self.timesolts.astype("datetime64[D]")) / np.timedelta64(1, "D")
            time_in_day = np.tile(time_ind, [1, len_row, len_column, 1]).transpose((3, 1, 2, 0))
            data_list.append(time_in_day)
        if self.add_day_in_week and not is_time_nan:
            dayofweek = []
            for day in self.timesolts.astype("datetime64[D]"):
                dayofweek.append(datetime.datetime.strptime(str(day), '%Y-%m-%d').weekday())
            day_in_week = np.zeros(shape=(num_samples, len_row, len_column, 7))
            day_in_week[np.arange(num_samples), :, :, dayofweek] = 1
            data_list.append(day_in_week)
        # 外部数据集
        if ext_data is not None:
            if not is_time_nan:
                indexs = []
                for ts in self.timesolts:
                    ts_index = self.idx_of_ext_timesolts[ts]
                    indexs.append(ts_index)
                select_data = ext_data[indexs]  # T * ext_dim 选出所需要的时间步的数据
                for i in range(select_data.shape[1]):
                    data_ind = select_data[:, i]
                    data_ind = np.tile(data_ind, [1, len_row, len_column, 1]).transpose((3, 1, 2, 0))
                    data_list.append(data_ind)
            else:  # 没有给出具体的时间戳，只有外部数据跟原数据等长才能默认对接到一起
                if ext_data.shape[0] == df.shape[0]:
                    select_data = ext_data  # T * ext_dim
                    for i in range(select_data.shape[1]):
                        data_ind = select_data[:, i]
                        data_ind = np.tile(data_ind, [1, len_row, len_column, 1]).transpose((3, 1, 2, 0))
                        data_list.append(data_ind)
        data = np.concatenate(data_list, axis=-1)
        return data

    def _add_external_information_6d(self, df, ext_data=None):
        """
        增加外部信息（一周中的星期几/day of week，一天中的某个时刻/time of day，外部数据）

        Args:
            df(np.ndarray): 交通状态数据多维数组,
                (len_time, len_row, len_column, len_row, len_column, feature_dim)
            ext_data(np.ndarray): 外部数据

        Returns:
            np.ndarray: 融合后的外部数据和交通状态数据,
            (len_time, len_row, len_column, len_row, len_column, feature_dim)
        """
        num_samples, len_row, len_column, _, _, feature_dim = df.shape
        is_time_nan = np.isnan(self.timesolts).any()
        data_list = [df]
        if self.add_time_in_day and not is_time_nan:
            time_ind = (self.timesolts - self.timesolts.astype("datetime64[D]")) / np.timedelta64(1, "D")
            time_in_day = np.tile(time_ind, [1, len_row, len_column, len_row, len_column, 1]). \
                transpose((5, 1, 2, 3, 4, 0))
            data_list.append(time_in_day)
        if self.add_day_in_week and not is_time_nan:
            dayofweek = []
            for day in self.timesolts.astype("datetime64[D]"):
                dayofweek.append(datetime.datetime.strptime(str(day), '%Y-%m-%d').weekday())
            day_in_week = np.zeros(shape=(num_samples, len_row, len_column, len_row, len_column, 7))
            day_in_week[np.arange(num_samples), :, :, :, :, dayofweek] = 1
            data_list.append(day_in_week)
        # 外部数据集
        if ext_data is not None:
            if not is_time_nan:
                indexs = []
                for ts in self.timesolts:
                    ts_index = self.idx_of_ext_timesolts[ts]
                    indexs.append(ts_index)
                select_data = ext_data[indexs]  # T * ext_dim 选出所需要的时间步的数据
                for i in range(select_data.shape[1]):
                    data_ind = select_data[:, i]
                    data_ind = np.tile(data_ind, [1, len_row, len_column, len_row, len_column, 1]). \
                        transpose((5, 1, 2, 3, 4, 0))
                    data_list.append(data_ind)
            else:  # 没有给出具体的时间戳，只有外部数据跟原数据等长才能默认对接到一起
                if ext_data.shape[0] == df.shape[0]:
                    select_data = ext_data  # T * ext_dim
                    for i in range(select_data.shape[1]):
                        data_ind = select_data[:, i]
                        data_ind = np.tile(data_ind, [1, len_row, len_column, len_row, len_column, 1]). \
                            transpose((5, 1, 2, 3, 4, 0))
                        data_list.append(data_ind)
        data = np.concatenate(data_list, axis=-1)
        return data

    def _generate_input_data(self, df):
        """
        根据全局参数`input_window`和`output_window`，使用滑动窗口切分输入数据，
        产生模型需要的张量输入。即使用过去`input_window`长度的时间序列去预测
        未来`output_window`长度的时间序列。

        Args:
            df (np.ndarray): 数据数组，shape: (len_time, ..., feature_dim)

        Returns:
            tuple: 包含两个数组的元组：
                - x (np.ndarray): 模型输入数据, (num_samples, input_window, ..., feature_dim)
                - y (np.ndarray): 模型输出（预测目标）数据, (num_samples, output_window, ..., feature_dim)
        """
        num_samples = df.shape[0]
        # 构造输入时间窗口的偏移量：从 -(input_window-1) 到 0，表示过去 input_window 个时间步
        x_offsets = np.sort(np.concatenate((np.arange(-self.input_window + 1, 1, 1),)))
        # 构造输出时间窗口的偏移量：从 1 到 output_window，表示未来 output_window 个时间步
        y_offsets = np.sort(np.arange(1, self.output_window + 1, 1))

        x, y = [], []
        min_t = abs(min(x_offsets))  # 起始时间步（确保有足够的历史数据）
        max_t = abs(num_samples - abs(max(y_offsets)))  # 结束时间步（确保有足够的未来数据）
        for t in range(min_t, max_t):
            x_t = df[t + x_offsets, ...]  # 取过去 input_window 个时间步的数据作为输入
            y_t = df[t + y_offsets, ...]  # 取未来 output_window 个时间步的数据作为目标
            x.append(x_t)
            y.append(y_t)
        x = np.stack(x, axis=0)  # 堆叠为 (num_samples, input_window, ..., feature_dim)
        y = np.stack(y, axis=0)  # 堆叠为 (num_samples, output_window, ..., feature_dim)
        return x, y

    def _generate_data(self):
        """
        加载数据文件（.dyna/.grid/.od/.gridod）和外部数据（.ext），
        将二者融合后以 (X, y) 的形式返回。支持加载多个数据文件并拼接。

        Returns:
            tuple: 包含两个数组的元组：
                - x (np.ndarray): 模型输入数据, (num_samples, input_window, ..., feature_dim)
                - y (np.ndarray): 模型输出数据, (num_samples, output_window, ..., feature_dim)
        """
        # 处理多数据文件的情况（支持传入文件名列表）
        if isinstance(self.data_files, list):
            data_files = self.data_files.copy()
        else:  # 单文件名字符串转为列表
            data_files = [self.data_files].copy()
        # 加载外部数据（如天气、事件等）
        if self.load_external and os.path.exists(self.data_path + self.ext_file + '.ext'):
            ext_data = self._load_ext()
        else:
            ext_data = None
        x_list, y_list = [], []
        for filename in data_files:
            df = self._load_dyna(filename)  # 加载交通状态数据，shape: (len_time, ..., feature_dim)
            if self.load_external:
                df = self._add_external_information(df, ext_data)  # 融合外部信息
            x, y = self._generate_input_data(df)  # 滑动窗口切分
            # x: (num_samples, input_window, ..., feature_dim)
            # y: (num_samples, output_window, ..., feature_dim)
            x_list.append(x)
            y_list.append(y)
        x = np.concatenate(x_list)  # 拼接多个数据文件的样本
        y = np.concatenate(y_list)
        self._logger.info("Dataset created")
        self._logger.info("x shape: " + str(x.shape) + ", y shape: " + str(y.shape))
        return x, y

    def _split_train_val_test(self, x, y):
        """
        按照 train_rate 和 eval_rate 划分训练集、验证集、测试集。
        划分方式为按时间顺序切分（前 train_rate 为训练集，中间 eval_rate 为验证集，最后为测试集）。
        若开启缓存，会将划分后的数据保存为 .npz 文件。

        Args:
            x (np.ndarray): 输入数据, (num_samples, input_window, ..., feature_dim)
            y (np.ndarray): 输出数据, (num_samples, output_window, ..., feature_dim)

        Returns:
            tuple: 包含六个数组的元组：
                - x_train: 训练集输入
                - y_train: 训练集输出
                - x_val: 验证集输入
                - y_val: 验证集输出
                - x_test: 测试集输入
                - y_test: 测试集输出
        """
        test_rate = 1 - self.train_rate - self.eval_rate  # 测试集比例
        num_samples = x.shape[0]
        num_test = round(num_samples * test_rate)     # 测试集样本数
        num_train = round(num_samples * self.train_rate)  # 训练集样本数
        num_val = num_samples - num_test - num_train  # 验证集样本数（剩余部分）

        # 按时间顺序切分：前段训练、中段验证、后段测试
        # train
        x_train, y_train = x[:num_train], y[:num_train]
        # val
        x_val, y_val = x[num_train: num_train + num_val], y[num_train: num_train + num_val]
        # test
        x_test, y_test = x[-num_test:], y[-num_test:]
        self._logger.info("train\t" + "x: " + str(x_train.shape) + ", y: " + str(y_train.shape))
        self._logger.info("eval\t" + "x: " + str(x_val.shape) + ", y: " + str(y_val.shape))
        self._logger.info("test\t" + "x: " + str(x_test.shape) + ", y: " + str(y_test.shape))

        if self.cache_dataset:
            ensure_dir(self.cache_file_folder)
            np.savez_compressed(
                self.cache_file_name,
                x_train=x_train,
                y_train=y_train,
                x_test=x_test,
                y_test=y_test,
                x_val=x_val,
                y_val=y_val,
            )
            self._logger.info('Saved at ' + self.cache_file_name)
        return x_train, y_train, x_val, y_val, x_test, y_test

    def _generate_train_val_test(self):
        """
        加载原始数据、进行滑动窗口切分，并划分训练集、验证集、测试集。
        这是完整的数据处理入口，当没有可用缓存时调用。

        Returns:
            tuple: 包含六个数组的元组（x_train, y_train, x_val, y_val, x_test, y_test）
        """
        x, y = self._generate_data()  # 加载并切分数据
        return self._split_train_val_test(x, y)  # 划分数据集

    def _load_cache_train_val_test(self):
        """
        从缓存文件中加载之前处理好的训练集、验证集、测试集数据。
        缓存文件为 .npz 格式，包含 x_train、y_train 等六个键。

        Returns:
            tuple: 包含六个数组的元组（x_train, y_train, x_val, y_val, x_test, y_test）
        """
        self._logger.info('Loading ' + self.cache_file_name)
        cat_data = np.load(self.cache_file_name)  # 加载 .npz 缓存文件
        x_train = cat_data['x_train']
        y_train = cat_data['y_train']
        x_test = cat_data['x_test']
        y_test = cat_data['y_test']
        x_val = cat_data['x_val']
        y_val = cat_data['y_val']
        self._logger.info("train\t" + "x: " + str(x_train.shape) + ", y: " + str(y_train.shape))
        self._logger.info("eval\t" + "x: " + str(x_val.shape) + ", y: " + str(y_val.shape))
        self._logger.info("test\t" + "x: " + str(x_test.shape) + ", y: " + str(y_test.shape))
        return x_train, y_train, x_val, y_val, x_test, y_test

    def _get_scalar(self, scaler_type, x_train, y_train):
        """
        根据全局参数`scaler_type`选择数据归一化方法，并基于训练数据计算归一化参数。
        支持的归一化方法：normal（最大值归一化）、standard（标准化）、minmax01（0-1归一化）、
        minmax11（-1到1归一化）、log（对数归一化）、none（不归一化）。

        Args:
            scaler_type (str): 归一化类型名称
            x_train (np.ndarray): 训练数据 X，用于计算归一化参数
            y_train (np.ndarray): 训练数据 y，用于计算归一化参数

        Returns:
            Scaler: 归一化对象，具有 transform 和 inverse_transform 方法
        """
        if scaler_type == "normal":
            scaler = NormalScaler(maxx=max(x_train.max(), y_train.max()))
            self._logger.info('NormalScaler max: ' + str(scaler.max))
        elif scaler_type == "standard":
            scaler = StandardScaler(mean=x_train.mean(), std=x_train.std())
            self._logger.info('StandardScaler mean: ' + str(scaler.mean) + ', std: ' + str(scaler.std))
        elif scaler_type == "minmax01":
            scaler = MinMax01Scaler(
                maxx=max(x_train.max(), y_train.max()), minn=min(x_train.min(), y_train.min()))
            self._logger.info('MinMax01Scaler max: ' + str(scaler.max) + ', min: ' + str(scaler.min))
        elif scaler_type == "minmax11":
            scaler = MinMax11Scaler(
                maxx=max(x_train.max(), y_train.max()), minn=min(x_train.min(), y_train.min()))
            self._logger.info('MinMax11Scaler max: ' + str(scaler.max) + ', min: ' + str(scaler.min))
        elif scaler_type == "log":
            scaler = LogScaler()
            self._logger.info('LogScaler')
        elif scaler_type == "none":
            scaler = NoneScaler()
            self._logger.info('NoneScaler')
        else:
            raise ValueError('Scaler type error!')
        return scaler

    def _add_noise(self, x_test):
        """
        根据全局参数`noise_type`选择噪声类型，按照`disturb_rate`比例随机对测试数据 X 添加噪声。
        用于鲁棒性测试，评估模型在数据受到干扰时的表现。

        Args:
            x_test (np.ndarray): 测试数据 X

        Returns:
            np.ndarray: 添加噪声后的测试数据 X

        Raises:
            ValueError: 当噪声类型不是 'zero' 或 'gaussian' 时
        """
        if self.noise_type == "zero":
            self._logger.info('zero noise \trate: ' + str(self.disturb_rate))
            x_test_disturbed = zero_noise(x_test, self.disturb_rate, self.output_dim)
        elif self.noise_type == "gaussian":
            self._logger.info('gaussian noise \trate: ' + str(self.disturb_rate) +
                              ", mean: " + str(self.noise_mean) + ", std: " + str(self.noise_SD))
            x_test_disturbed = gaussian_noise(x_test, self.disturb_rate,
                                              self.noise_mean, self.noise_SD, self.output_dim)
        else:
            raise ValueError('noise type error!')
        return x_test_disturbed

    def get_data(self):
        """
        获取数据的 DataLoader，包括训练数据、验证数据、测试数据。
        完整的数据处理流程：
        1. 加载或从缓存读取数据
        2. 可选地对测试集添加噪声（鲁棒性测试）
        3. 计算归一化参数并应用归一化
        4. 构建 DataLoader 并返回

        Returns:
            tuple: 包含三个 DataLoader 的元组：
                - train_dataloader: 训练集 DataLoader
                - eval_dataloader: 验证集 DataLoader
                - test_dataloader: 测试集 DataLoader
        """
        # ========== 步骤1: 加载数据集 ==========
        x_train, y_train, x_val, y_val, x_test, y_test = [], [], [], [], [], []
        if self.data is None:
            self.data = {}
            if self.cache_dataset and os.path.exists(self.cache_file_name):
                x_train, y_train, x_val, y_val, x_test, y_test = self._load_cache_train_val_test()  # 从缓存加载
            else:
                x_train, y_train, x_val, y_val, x_test, y_test = self._generate_train_val_test()  # 从原始数据生成
        # ========== 步骤2: 鲁棒性测试（可选） ==========
        if self.robustness_test:
            x_test = self._add_noise(x_test)  # 对测试集输入添加随机扰动
        # ========== 步骤3: 数据归一化 ==========
        self.feature_dim = x_train.shape[-1]  # 总特征维度（交通数据特征 + 外部信息特征）
        self.ext_dim = self.feature_dim - self.output_dim  # 外部信息维度
        # 对交通数据部分（前 output_dim 维）进行归一化
        self.scaler = self._get_scalar(self.scaler_type,
                                       x_train[..., :self.output_dim], y_train[..., :self.output_dim])
        # 对外部信息部分（后 ext_dim 维）进行归一化
        self.ext_scaler = self._get_scalar(self.ext_scaler_type,
                                           x_train[..., self.output_dim:], y_train[..., self.output_dim:])
        # 应用归一化到训练集、验证集、测试集的交通数据特征
        x_train[..., :self.output_dim] = self.scaler.transform(x_train[..., :self.output_dim])
        y_train[..., :self.output_dim] = self.scaler.transform(y_train[..., :self.output_dim])
        x_val[..., :self.output_dim] = self.scaler.transform(x_val[..., :self.output_dim])
        y_val[..., :self.output_dim] = self.scaler.transform(y_val[..., :self.output_dim])
        x_test[..., :self.output_dim] = self.scaler.transform(x_test[..., :self.output_dim])
        y_test[..., :self.output_dim] = self.scaler.transform(y_test[..., :self.output_dim])
        if self.normal_external:
            # 对外部信息特征也进行归一化
            x_train[..., self.output_dim:] = self.ext_scaler.transform(x_train[..., self.output_dim:])
            y_train[..., self.output_dim:] = self.ext_scaler.transform(y_train[..., self.output_dim:])
            x_val[..., self.output_dim:] = self.ext_scaler.transform(x_val[..., self.output_dim:])
            y_val[..., self.output_dim:] = self.ext_scaler.transform(y_val[..., self.output_dim:])
            x_test[..., self.output_dim:] = self.ext_scaler.transform(x_test[..., self.output_dim:])
            y_test[..., self.output_dim:] = self.ext_scaler.transform(y_test[..., self.output_dim:])
        # ========== 步骤4: 构建 DataLoader ==========
        # 将训练集的 X 和 y 配对为列表，验证集和测试集同理
        # train_data[i] 是一个元组 (x_train[i], y_train[i])
        train_data = list(zip(x_train, y_train))
        eval_data = list(zip(x_val, y_val))
        test_data = list(zip(x_test, y_test))
        # 生成 DataLoader
        self.train_dataloader, self.eval_dataloader, self.test_dataloader = \
            generate_dataloader(train_data, eval_data, test_data, self.feature_name,
                                self.batch_size, self.num_workers, pad_with_last_sample=self.pad_with_last_sample)
        self.num_batches = len(self.train_dataloader)  # 记录训练集的 batch 数量
        return self.train_dataloader, self.eval_dataloader, self.test_dataloader

    def get_data_feature(self):
        """
        返回数据集特征字典。子类必须实现此方法，返回模型训练和推理所需的
        数据集元信息（如归一化器、邻接矩阵、节点数、特征维度等）。

        Returns:
            dict: 包含数据集相关特征的字典

        Raises:
            NotImplementedError: 子类未实现时抛出
        """
        raise NotImplementedError('Please implement the function `get_data_feature()`.')
