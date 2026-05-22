"""
配置解析器模块。

本模块提供 ConfigParser 类，用于解析和管理交通预测框架中各阶段（数据加载、模型、
执行器、评估器）的配置参数。配置的优先级为：命令行参数 > 配置文件 > 默认配置。
支持从 JSON 配置文件加载参数、合并命令行传入参数、加载各模块默认配置以及初始化
GPU/CPU 计算设备。
"""

import os
import json
import torch


class ConfigParser(object):
    """
    配置解析器类，用于解析用户定义的参数，并使用这些参数修改流水线各阶段的参数设置。

    注意：目前各阶段的参数存放在同一个 dict 中，因此需要编程时保证命名空间不冲突。
    config 优先级：命令行 > config file > default config
    """

    def __init__(self, task, model, dataset, config_file=None,
                 saved_model=True, train=True, other_args=None, hyper_config_dict=None):
        """
        初始化配置解析器。按照以下顺序加载配置：
        1. 解析外部传入的参数（命令行参数、超参数调整参数）
        2. 解析配置文件中的参数（JSON 格式）
        3. 加载各模块的默认配置（模型、数据集、执行器、评估器）
        4. 初始化计算设备（GPU/CPU）

        Args:
            task (str): 任务类型，如 'traffic_state_pred'、'traj_loc_pred' 等，用户必须指定
            model (str): 模型名称，如 'GRU'、'STGCN' 等，用户必须指定
            dataset (str): 数据集名称，如 'METR_LA' 等，用户必须指定
            config_file (str): 配置文件的文件名（不含后缀），将在项目根目录下搜索对应的 .json 文件
            saved_model (bool): 是否保存训练好的模型，默认为 True
            train (bool): 是否进行训练模式，默认为 True（map_matching 任务强制为 False）
            other_args (dict): 通过命令行传入的其他参数，以键值对形式传入
            hyper_config_dict (dict): 超参数调整时传入的待调整参数，优先级低于命令行参数
        """
        self.config = {}  # 存储所有配置项的核心字典
        self._parse_external_config(task, model, dataset, saved_model, train, other_args, hyper_config_dict)
        self._parse_config_file(config_file)
        self._load_default_config()
        self._init_device()

    def _parse_external_config(self, task, model, dataset,
                               saved_model=True, train=True, other_args=None, hyper_config_dict=None):
        """
        解析外部传入的参数，包括任务类型、模型名称、数据集名称、命令行参数和超参数。

        Args:
            task (str): 任务类型，不能为空
            model (str): 模型名称，不能为空
            dataset (str): 数据集名称，不能为空
            saved_model (bool): 是否保存模型
            train (bool): 是否训练模式
            other_args (dict): 命令行附加参数
            hyper_config_dict (dict): 超参数调整参数，优先级低于命令行参数

        Raises:
            ValueError: 当 task、model 或 dataset 为 None 时抛出异常
        """
        if task is None:
            raise ValueError('the parameter task should not be None!')
        if model is None:
            raise ValueError('the parameter model should not be None!')
        if dataset is None:
            raise ValueError('the parameter dataset should not be None!')
        # 目前暂定这三个参数必须由用户指定
        self.config['task'] = task
        self.config['model'] = model
        self.config['dataset'] = dataset
        self.config['saved_model'] = saved_model
        self.config['train'] = False if task == 'map_matching' else train  # 地图匹配任务不支持训练模式
        if other_args is not None:
            # TODO: 这里可以设计加入参数检查，哪些参数是允许用户通过命令行修改的
            for key in other_args:
                self.config[key] = other_args[key]  # 命令行参数直接覆盖到 config 中
        if hyper_config_dict is not None:
            # 超参数调整时传入的待调整的参数，优先级低于命令行参数
            for key in hyper_config_dict:
                if key not in self.config:  # 仅在命令行未设置该参数时才使用超参数
                    self.config[key] = hyper_config_dict[key]

    def _parse_config_file(self, config_file):
        """
        从 JSON 配置文件中加载参数。仅当某个键尚未在 config 中存在时才写入，
        因此配置文件的优先级低于外部传入的参数。

        Args:
            config_file (str): 配置文件名（不含 .json 后缀），在项目根目录下查找

        Raises:
            FileNotFoundError: 当指定的配置文件不存在时抛出异常
        """
        if config_file is not None:
            # TODO: 对 config file 的格式进行检查
            if os.path.exists('./{}.json'.format(config_file)):
                with open('./{}.json'.format(config_file), 'r') as f:
                    x = json.load(f)
                    for key in x:
                        if key not in self.config:
                            self.config[key] = x[key]  # 仅当命令行未设置该参数时才使用文件中的值
            else:
                raise FileNotFoundError(
                    'Config file {}.json is not found. Please ensure \
                    the config file is in the root dir and is a JSON \
                    file.'.format(config_file))

    def _load_default_config(self):
        """
        加载各模块的默认配置。包括：
        1. 从 task_config.json 加载任务配置，验证模型和数据集的支持情况
        2. 加载数据集类、执行器、评估器等模块类名
        3. 加载模型、数据集、执行器、评估器各自的默认参数配置
        4. 加载数据集目录下的 config.json（包含数据集元信息）

        Raises:
            ValueError: 当任务不被支持或模型不被该任务支持时抛出异常
        """
        # 首先加载 task config
        with open('./libcity/config/task_config.json', 'r') as f:
            task_config = json.load(f)
            if self.config['task'] not in task_config:
                raise ValueError(
                    'task {} is not supported.'.format(self.config['task']))
            task_config = task_config[self.config['task']]  # 获取当前任务的配置项
            # 验证模型和数据集是否被当前任务支持
            if self.config['model'] not in task_config['allowed_model']:
                raise ValueError('task {} do not support model {}'.format(
                    self.config['task'], self.config['model']))
            model = self.config['model']
            # 加载 dataset、executor、evaluator 的模块类名
            if 'dataset_class' not in self.config:
                self.config['dataset_class'] = task_config[model]['dataset_class']
            if self.config['task'] == 'traj_loc_pred' and 'traj_encoder' not in self.config:
                self.config['traj_encoder'] = task_config[model]['traj_encoder']  # 轨迹预测任务需要轨迹编码器
            if self.config['task'] == 'eta' and 'eta_encoder' not in self.config:
                self.config['eta_encoder'] = task_config[model]['eta_encoder']  # 到达时间估计任务需要ETA编码器
            if 'executor' not in self.config:
                self.config['executor'] = task_config[model]['executor']
            if 'evaluator' not in self.config:
                self.config['evaluator'] = task_config[model]['evaluator']
            # 对于 LSTM、RNN、GRU 使用的都是同一个 RNN 类，只是内部 RNN 模块不同，这里做统一映射
            if self.config['model'].upper() in ['LSTM', 'GRU', 'RNN']:
                self.config['rnn_type'] = self.config['model']  # 记录具体的 RNN 类型
                self.config['model'] = 'RNN'  # 统一使用 RNN 类
            # if self.config['dataset'] not in task_config['allowed_dataset']:
            #     raise ValueError('task {} do not support dataset {}'.format(
            #         self.config['task'], self.config['dataset']))
        # 接着加载每个阶段的 default config（模型、数据集、执行器、评估器）
        default_file_list = []
        # 模型默认配置文件路径
        default_file_list.append('model/{}/{}.json'.format(self.config['task'], self.config['model']))
        # 数据集默认配置文件路径
        default_file_list.append('data/{}.json'.format(self.config['dataset_class']))
        # 执行器默认配置文件路径
        default_file_list.append('executor/{}.json'.format(self.config['executor']))
        # 评估器默认配置文件路径
        default_file_list.append('evaluator/{}.json'.format(self.config['evaluator']))
        # 依次加载所有默认配置文件，仅当键不存在时才写入（保证高优先级参数不被覆盖）
        for file_name in default_file_list:
            with open('./libcity/config/{}'.format(file_name), 'r') as f:
                x = json.load(f)
                for key in x:
                    if key not in self.config:
                        self.config[key] = x[key]
        # 加载数据集目录下的 config.json，包含数据集的元信息（如坐标范围、节点数等）
        with open('./raw_data/{}/config.json'.format(self.config['dataset']), 'r') as f:
            x = json.load(f)
            for key in x:
                if key == 'info':
                    # 'info' 字段下的键值对需要展开到顶层 config 中
                    for ik in x[key]:
                        if ik not in self.config:
                            self.config[ik] = x[key][ik]
                else:
                    if key not in self.config:
                        self.config[key] = x[key]

    def _init_device(self):
        """
        初始化计算设备。根据配置参数决定使用 GPU 还是 CPU。
        如果配置中指定使用 GPU 且 CUDA 可用，则设置对应的 GPU 设备；
        否则使用 CPU 进行计算。
        """
        use_gpu = self.config.get('gpu', True)        # 是否使用 GPU，默认启用
        gpu_id = self.config.get('gpu_id', 0)          # 使用第几块 GPU，默认为 0
        if use_gpu:
            torch.cuda.set_device(gpu_id)
        self.config['device'] = torch.device(
            "cuda:%d" % gpu_id if torch.cuda.is_available() and use_gpu else "cpu")

    def get(self, key, default=None):
        """
        获取配置项的值，若键不存在则返回默认值。

        Args:
            key (str): 配置项的键名
            default: 键不存在时返回的默认值，默认为 None

        Returns:
            配置项的值或默认值
        """
        return self.config.get(key, default)

    def __getitem__(self, key):
        """
        通过下标访问配置项。如果键不存在则抛出 KeyError。

        Args:
            key (str): 配置项的键名

        Returns:
            配置项的值

        Raises:
            KeyError: 当键不存在于配置中时
        """
        if key in self.config:
            return self.config[key]
        else:
            raise KeyError('{} is not in the config'.format(key))

    def __setitem__(self, key, value):
        """
        通过下标设置配置项的值。

        Args:
            key (str): 配置项的键名
            value: 配置项的值
        """
        self.config[key] = value

    def __contains__(self, key):
        """
        判断某个键是否存在于配置中（支持 in 操作符）。

        Args:
            key (str): 配置项的键名

        Returns:
            bool: 键是否存在
        """
        return key in self.config

    # 支持迭代操作，可以遍历所有配置项的键
    def __iter__(self):
        """
        返回配置字典键的迭代器，支持 for 循环遍历配置项。

        Returns:
            iterator: 配置字典键的迭代器
        """
        return self.config.__iter__()
