"""
批数据处理模块。

本模块提供 Batch 和 BatchPAD 两个类，用于将多个样本组织成一个批次（batch），
方便在训练和推理过程中进行批量数据处理。Batch 类处理等长特征的批次数据，
BatchPAD 类在 Batch 基础上增加了对变长序列的填充（padding）和截断功能，
适用于轨迹等长度不一的数据。
"""

import torch
import numpy as np


class Batch(object):
    """
    基础批次数据类。将多个样本的各特征组织到一起，支持按特征名访问、
    数据类型转换（转为 torch.Tensor 或 np.ndarray）。

    内部使用字典 self.data 存储数据，键为特征名，值为该特征在批次中所有样本的列表。
    """

    def __init__(self, feature_name):
        """
        初始化 Batch 对象。

        Args:
            feature_name (dict): 特征名称到数据类型的映射字典。
                key 为特征名称（如 'X'、'y'），value 为数据类型字符串（如 'int'、'float'）。
                定义了该 batch 中包含哪些特征以及每个特征的数据类型。
        """
        self.data = {}               # 存储批次中所有特征的数据，键为特征名
        self.feature_name = feature_name  # 特征名到数据类型的映射
        for key in feature_name:
            self.data[key] = []      # 为每个特征初始化一个空列表

    def __getitem__(self, key):
        """
        通过特征名获取该特征在批次中的所有数据。

        Args:
            key (str): 特征名称

        Returns:
            list: 该特征在批次中所有样本的数据列表

        Raises:
            KeyError: 当指定的特征名不在批次中时
        """
        if key in self.data:
            return self.data[key]
        else:
            raise KeyError('{} is not in the batch'.format(key))

    def __setitem__(self, key, value):
        """
        通过特征名设置该特征在批次中的数据。

        Args:
            key (str): 特征名称
            value: 要设置的数据

        Raises:
            KeyError: 当指定的特征名不在批次中时
        """
        if key in self.data:
            self.data[key] = value
        else:
            raise KeyError('{} is not in the batch'.format(key))

    def append(self, item):
        """
        向批次中追加一个新样本。

        Args:
            item (list): 一组输入数据，元素顺序须与 feature_name 的键顺序一致。
                例如 feature_name 为 {'X': 'float', 'y': 'float'}，
                则 item 应为 [X_data, y_data]。

        Raises:
            KeyError: 当 item 的长度与 feature_name 不一致时
        """
        if len(item) != len(self.feature_name):
            raise KeyError('when append a batch, item is not equal length with feature_name')
        for i, key in enumerate(self.feature_name):
            self.data[key].append(item[i])  # 按顺序将每个元素追加到对应特征的列表中

    def to_tensor(self, device):
        """
        将批次中所有特征数据从 Python 列表转换为 PyTorch Tensor，并转移到指定设备上。
        根据 feature_name 中定义的数据类型，分别使用 LongTensor（int）或 FloatTensor（float）。

        Args:
            device (torch.device): 目标设备，如 torch.device('cuda:0') 或 torch.device('cpu')

        Raises:
            TypeError: 当特征的数据类型不是 'int' 或 'float' 时
        """
        for key in self.data:
            if self.feature_name[key] == 'int':
                self.data[key] = torch.LongTensor(np.array(self.data[key])).to(device)
            elif self.feature_name[key] == 'float':
                self.data[key] = torch.FloatTensor(np.array(self.data[key])).to(device)
            else:
                raise TypeError(
                    'Batch to_tensor, only support int, float but you give {}'.format(self.feature_name[key]))

    def to_ndarray(self):
        """
        将批次中所有特征数据从 Python 列表转换为 NumPy 数组。

        Raises:
            TypeError: 当特征的数据类型不是 'int' 或 'float' 时
        """
        for key in self.data:
            if self.feature_name[key] == 'int':
                self.data[key] = np.array(self.data[key])
            elif self.feature_name[key] == 'float':
                self.data[key] = np.array(self.data[key])
            else:
                raise TypeError(
                    'Batch to_ndarray, only support int, float but you give {}'.format(self.feature_name[key]))


class BatchPAD(Batch):
    """
    支持变长序列填充的批次数据类，继承自 Batch。

    在 Batch 的基础上增加了对变长特征的自动补齐（padding）和截断功能。
    适用于轨迹预测等输入序列长度不一致的任务。补齐操作通过 padding() 方法触发，
    填充值由 pad_item 字典指定，最大长度由 pad_max_len 字典控制。
    """

    def __init__(self, feature_name, pad_item=None, pad_max_len=None):
        """
        初始化 BatchPAD 对象。

        Args:
            feature_name (dict): 特征名称到数据类型的映射字典。
                除了支持 'int'、'float' 外，还支持 'array of int'、'no_pad_int'、
                'no_pad_float'、'no_tensor' 等特殊类型。
            pad_item (dict): 需要进行填充的特征名到填充值的映射。
                例如 {'current_loc': 0} 表示对 current_loc 特征用 0 填充。
                不在该字典中的特征不会被填充。
            pad_max_len (dict): 特征名到最大填充长度的映射。
                用于截断过长的特征序列。若未指定，则以批次中最长的序列长度为基准。
        """
        super().__init__(feature_name=feature_name)
        # 默认是根据 batch 中每个特征最长的长度来补齐，如果某个特征的长度超过了 pad_max_len 则进行剪切
        self.pad_len = {}                    # 记录每个需要填充的特征当前的最大长度
        self.origin_len = {}                 # 用于记录补齐前各特征的原始长度，便于后续还原
        self.pad_max_len = pad_max_len if pad_max_len is not None else {}
        self.pad_item = pad_item if pad_item is not None else {}
        for key in feature_name:
            self.data[key] = []
            if key in self.pad_item:
                self.pad_len[key] = 0        # 初始化最大长度为 0，后续在 append 中更新
                self.origin_len[key] = []    # 记录该特征每个样本的原始长度

    def append(self, item):
        """
        向批次中追加一个新样本。对于需要填充的特征，同时记录其原始长度并更新最大长度。

        Args:
            item (list): 一组输入数据，元素顺序须与 feature_name 的键顺序一致。

        Raises:
            KeyError: 当 item 的长度与 feature_name 不一致时
        """
        if len(item) != len(self.feature_name):
            raise KeyError('when append a batch, item is not equal length with feature_name')
        for i, key in enumerate(self.feature_name):
            # 需保证 item 每个特征的顺序与初始化时传入的 feature_name 中特征的顺序一致
            self.data[key].append(item[i])
            if key in self.pad_item:
                self.origin_len[key].append(len(item[i]))  # 记录该样本此特征的原始长度
                if self.pad_len[key] < len(item[i]):
                    # 保持 pad_len 是批次中的最大长度
                    self.pad_len[key] = len(item[i])

    def padding(self):
        """
        对批次中需要填充的特征进行补齐操作（仅支持一维序列特征）。
        短于最大长度的序列用 pad_item 中指定的填充值补齐；长于最大长度的序列被截断，
        截断原则是保留序列末尾的元素（因为是时间序列，近期数据更重要）。
        """
        for key in self.pad_item:
            # 只对在 pad_item 中的特征进行补齐
            if key not in self.data:
                raise KeyError('when pad a batch, raise this error!')
            max_len = self.pad_len[key]  # 取批次中该特征的最大长度
            if key in self.pad_max_len:
                max_len = min(self.pad_max_len[key], max_len)  # 若设定了最大长度限制，则取较小值
            for i in range(len(self.data[key])):
                if len(self.data[key][i]) < max_len:
                    # 序列较短时，用填充值补齐到 max_len
                    self.data[key][i] += [self.pad_item[key]] * \
                        (max_len - len(self.data[key][i]))
                else:
                    # 截取的原则是，抛弃前面的点
                    # 因为是时间序列嘛，保留最近的数据更有意义
                    self.data[key][i] = self.data[key][i][-max_len:]
                    # 对于剪切了的，我们没办法还原，但至少不要使他出错
                    self.origin_len[key][i] = max_len

    def get_origin_len(self, key):
        """
        获取指定特征在补齐前的原始长度列表。

        Args:
            key (str): 特征名称

        Returns:
            list: 该特征在批次中各样本的原始长度
        """
        return self.origin_len[key]

    def to_tensor(self, device):
        """
        将批次中所有特征数据转换为 PyTorch Tensor 并转移到指定设备。
        支持多种数据类型：
        - 'int': 整数标量，转为 LongTensor
        - 'float': 浮点标量，转为 FloatTensor
        - 'array of int': 嵌套的整数数组列表（如二维轨迹），逐个转换为 LongTensor
        - 'no_pad_int': 不需要填充的整数列表，直接转为 LongTensor
        - 'no_pad_float': 不需要填充的浮点列表，直接转为 FloatTensor
        - 'no_tensor': 保持原始格式，不进行转换

        Args:
            device (torch.device): 目标设备，如 torch.device('cuda:0') 或 torch.device('cpu')

        Raises:
            TypeError: 当遇到不支持的数据类型时
        """
        for key in self.data:
            if self.feature_name[key] == 'int':
                self.data[key] = torch.LongTensor(np.array(self.data[key])).to(device)
            elif self.feature_name[key] == 'float':
                self.data[key] = torch.FloatTensor(np.array(self.data[key])).to(device)
            elif self.feature_name[key] == 'array of int':
                # 嵌套数组，需要逐样本、逐元素进行转换
                for i in range(len(self.data[key])):
                    for j in range(len(self.data[key][i])):
                        try:
                            self.data[key][i][j] = torch.LongTensor(np.array(self.data[key][i][j])).to(device)
                        except TypeError:
                            print('device is ', device)
                            exit()
            elif self.feature_name[key] == 'no_pad_int':
                # 不需要填充的整数列表，每个样本独立转为 Tensor
                for i in range(len(self.data[key])):
                    self.data[key][i] = torch.LongTensor(np.array(self.data[key][i])).to(device)
            elif self.feature_name[key] == 'no_pad_float':
                # 不需要填充的浮点列表，每个样本独立转为 Tensor
                for i in range(len(self.data[key])):
                    self.data[key][i] = torch.FloatTensor(np.array(self.data[key][i])).to(device)
            elif self.feature_name[key] == 'no_tensor':
                pass  # 保持原始格式，不做任何转换
            else:
                raise TypeError(
                    'Batch to_tensor, only support int, float but you give {}'.format(self.feature_name[key]))
