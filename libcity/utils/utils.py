"""
通用工具函数模块。

本模块提供了 Bigscity-LibCity 框架中的各类通用工具函数，包括：
- 动态类加载：根据配置字符串动态查找并加载执行器、模型和评估器类
- 日志管理：创建带有文件和控制台输出的 Logger 实例
- 命名规则转换：在驼峰命名法和下划线命名法之间进行转换
- 数据预处理：按照滑动窗口方式切分时序数据
- 随机种子设置：统一设置 Python、NumPy 和 PyTorch 的随机种子
"""

import importlib
import logging
import datetime
import os
import sys
import re
import numpy as np
import random
import torch
from pathlib import Path


# 项目根目录路径，指向 libcity 包的上一级目录
LIBCITY_ROOT = Path(__file__).resolve().parents[1]


def _camel_to_snake(name):
    """
    将驼峰命名法（CamelCase）转换为下划线命名法（snake_case）。

    例如: 'TrafficStatePred' -> 'traffic_state_pred'

    Args:
        name(str): 驼峰命名法格式的字符串。

    Returns:
        str: 下划线命名法格式的字符串。
    """
    first_pass = re.sub(r'(.)([A-Z][a-z]+)', r'\1_\2', name)
    return re.sub(r'([a-z0-9])([A-Z])', r'\1_\2', first_pass).lower()


def _load_class_from_file(module_name, file_path, class_name):
    """
    从指定的 Python 文件中动态加载类。

    使用 importlib 动态创建模块规范（spec），从文件路径加载模块，
    然后从中获取指定名称的类。

    Args:
        module_name(str): 为动态加载的模块指定的唯一名称，用于注册到 sys.modules。
        file_path(str or Path): Python 文件的路径。
        class_name(str): 要从模块中获取的类名。

    Returns:
        type: 加载到的类对象。

    Raises:
        ImportError: 当无法为指定文件创建导入规范时抛出。
        AttributeError: 当模块中不存在指定名称的类时抛出。
    """
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None or spec.loader is None:
        raise ImportError('unable to create import spec for {}'.format(file_path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module  # 将模块注册到系统模块缓存中
    spec.loader.exec_module(module)
    return getattr(module, class_name)


def _load_class_from_candidate_dirs(candidate_dirs, class_name, namespace_prefix):
    """
    从多个候选目录中查找并加载指定名称的类。

    在候选目录中尝试查找与类名匹配的 Python 文件。支持两种文件名格式：
    1. 直接使用类名作为文件名（如 'TrafficStateExecutor.py'）
    2. 使用下划线命名法作为文件名（如 'traffic_state_executor.py'）

    Args:
        candidate_dirs(list of Path): 候选目录列表，按优先级排列。
        class_name(str): 要加载的类名（驼峰命名法）。
        namespace_prefix(str): 动态加载模块的命名空间前缀，用于避免模块名冲突。

    Returns:
        type: 加载到的类对象。

    Raises:
        AttributeError: 当在所有候选目录中都找不到匹配的类时抛出。
    """
    candidate_files = [class_name + '.py', _camel_to_snake(class_name) + '.py']
    for candidate_dir in candidate_dirs:
        for candidate_file in candidate_files:
            file_path = candidate_dir / candidate_file
            if not file_path.exists():
                continue
            module_name = '{}_{}_{}'.format(namespace_prefix, candidate_dir.name, class_name)
            try:
                return _load_class_from_file(module_name, file_path, class_name)
            except AttributeError:
                continue
    raise AttributeError('{} is not found'.format(class_name))


def get_executor(config, model, data_feature):
    """
    根据配置文件中的 'executor' 字段，动态加载并创建对应的执行器实例。

    在 libcity/executor 目录下查找与配置中 executor 名称匹配的 Python 文件，
    并实例化对应的执行器类。

    Args:
        config(ConfigParser): 配置对象，其中 config['executor'] 指定执行器类名。
        model(AbstractModel): 待训练或评估的模型实例。
        data_feature(dict): 数据集的特征信息字典。

    Returns:
        AbstractExecutor: 创建的执行器实例。

    Raises:
        AttributeError: 当找不到匹配的执行器类时抛出。
    """
    try:
        executor_class = _load_class_from_candidate_dirs(
            [LIBCITY_ROOT / 'executor'],
            config['executor'],
            'libcity_dynamic_executor'
        )
        return executor_class(config, model, data_feature)
    except AttributeError:
        raise AttributeError('executor is not found')


def get_model(config, data_feature):
    """
    根据配置文件中的 'model' 和 'task' 字段，动态加载并创建对应的模型实例。

    目前仅支持 'traffic_state_pred' 任务类型，从 libcity/model/traffic_flow_prediction
    目录下查找模型文件。

    Args:
        config(ConfigParser): 配置对象，其中 config['model'] 指定模型类名，
            config['task'] 指定任务类型。
        data_feature(dict): 数据集的特征信息字典，用于初始化模型。

    Returns:
        AbstractModel: 创建的模型实例。

    Raises:
        AttributeError: 当任务类型不支持或找不到匹配的模型类时抛出。
    """
    if config['task'] == 'traffic_state_pred':
        try:
            model_class = _load_class_from_candidate_dirs(
                [LIBCITY_ROOT / 'model' / 'traffic_flow_prediction'],
                config['model'],
                'libcity_dynamic_model'
            )
            return model_class(config, data_feature)
        except AttributeError:
            raise AttributeError('model is not found')
    else:
        raise AttributeError('task is not found')


def get_evaluator(config):
    """
    根据配置文件中的 'evaluator' 字段，动态加载并创建对应的评估器实例。

    通过 libcity.evaluator 包的模块导入机制加载评估器类。

    Args:
        config(ConfigParser): 配置对象，其中 config['evaluator'] 指定评估器类名。

    Returns:
        AbstractEvaluator: 创建的评估器实例。

    Raises:
        AttributeError: 当找不到匹配的评估器类时抛出。
    """
    try:
        return getattr(importlib.import_module('libcity.evaluator'),
                       config['evaluator'])(config)
    except AttributeError:
        raise AttributeError('evaluator is not found')


def get_logger(config, name=None):
    """
    创建并配置一个 Logger 实例，同时输出到日志文件和控制台。

    日志文件保存在 ./libcity/log/ 目录下，文件名包含实验 ID、模型名、
    数据集名和时间戳，便于区分不同实验的日志。

    Args:
        config(ConfigParser): 配置对象，包含 exp_id、model、dataset、log_level 等字段。
        name(str, optional): Logger 实例的名称，用于区分不同的 Logger。默认为 None。

    Returns:
        logging.Logger: 配置完成的 Logger 实例。
    """
    log_dir = './libcity/log'
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    # 日志文件名格式: 实验ID-模型名-数据集名-时间戳.log
    log_filename = '{}-{}-{}-{}.log'.format(config['exp_id'],
                                            config['model'], config['dataset'], get_local_time())
    logfilepath = os.path.join(log_dir, log_filename)

    logger = logging.getLogger(name)

    # 根据配置中的日志级别字符串映射为 logging 模块的级别常量
    log_level = config.get('log_level', 'INFO')

    if log_level.lower() == 'info':
        level = logging.INFO
    elif log_level.lower() == 'debug':
        level = logging.DEBUG
    elif log_level.lower() == 'error':
        level = logging.ERROR
    elif log_level.lower() == 'warning':
        level = logging.WARNING
    elif log_level.lower() == 'critical':
        level = logging.CRITICAL
    else:
        level = logging.INFO

    logger.setLevel(level)

    # 配置文件日志处理器：将日志写入文件
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    file_handler = logging.FileHandler(logfilepath)
    file_handler.setFormatter(formatter)

    # 配置控制台日志处理器：将日志输出到标准输出
    console_formatter = logging.Formatter(
        '%(asctime)s - %(levelname)s - %(message)s')
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(console_formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    logger.info('Log directory: %s', log_dir)
    return logger


def get_local_time():
    """
    获取当前本地时间，格式为 '月-日-年_时-分-秒'。

    Returns:
        str: 格式化的时间字符串，例如 'Jan-01-2024_12-00-00'。
    """
    cur = datetime.datetime.now()
    cur = cur.strftime('%b-%d-%Y_%H-%M-%S')
    return cur


def ensure_dir(dir_path):
    """
    确保指定目录存在，若不存在则递归创建该目录。

    Args:
        dir_path (str): 需要确保存在的目录路径。
    """
    if not os.path.exists(dir_path):
        os.makedirs(dir_path)


def trans_naming_rule(origin, origin_rule, target_rule):
    """
    在不同命名规则之间转换变量名。

    当前仅支持从 'upper_camel_case'（大驼峰命名法）转换为
    'under_score_rule'（下划线命名法）。

    Args:
        origin (str): 原始命名格式下的变量名。
        origin_rule (str): 源命名格式，目前仅支持 'upper_camel_case'。
        target_rule (str): 目标命名格式，目前仅支持 'under_score_rule'。

    Returns:
        str: 转换后的变量名。

    Raises:
        NotImplementedError: 当指定了不支持的命名规则转换组合时抛出。
    """
    target = ''
    if origin_rule == 'upper_camel_case' and target_rule == 'under_score_rule':
        for i, c in enumerate(origin):
            if i == 0:
                target = c.lower()  # 首字母直接转小写
            else:
                target += '_' + c.lower() if c.isupper() else c  # 大写字母前加下划线
        return target
    else:
        raise NotImplementedError(
            'trans naming rule only support from upper_camel_case to \
                under_score_rule')


def preprocess_data(data, config):
    """
    使用滑动窗口方式对时序数据进行切分，生成输入-输出数据对并划分训练集和测试集。

    对长度为 T 的时序数据，以 input_window 为输入窗口大小、output_window 为输出窗口大小，
    按步长为 1 的滑动窗口生成样本，再按 train_rate + eval_rate 的比例划分训练集和测试集。

    Args:
        data(np.ndarray): 原始时序数据，形状为 (T, ...)，其中 T 为时间步数。
        config(ConfigParser): 配置对象，包含 train_rate、eval_rate、input_window、output_window 等字段。

    Returns:
        tuple: 包含四个元素：
            - trainx(np.ndarray): 训练集输入，形状为 (train_size, input_window, ...)。
            - trainy(np.ndarray): 训练集标签，形状为 (train_size, output_window, ...)。
            - testx(np.ndarray): 测试集输入，形状为 (test_size, input_window, ...)。
            - testy(np.ndarray): 测试集标签，形状为 (test_size, output_window, ...)。
    """
    train_rate = config.get('train_rate', 0.7)
    eval_rate = config.get('eval_rate', 0.1)

    input_window = config.get('input_window', 12)  # 输入时间窗口大小
    output_window = config.get('output_window', 3)  # 输出时间窗口大小

    x, y = [], []
    # 使用滑动窗口切分数据：每次取 input_window + output_window 长度的片段
    for i in range(len(data) - input_window - output_window):
        a = data[i: i + input_window + output_window]  # 取 (in+out) 个时间步的片段
        x.append(a[0: input_window])  # 前 input_window 步作为输入
        y.append(a[input_window: input_window + output_window])  # 后 output_window 步作为标签
    x = np.array(x)  # (num_samples, input_window, ...)
    y = np.array(y)  # (num_samples, output_window, ...)

    # 按比例划分训练集（包含验证集）和测试集
    train_size = int(x.shape[0] * (train_rate + eval_rate))
    trainx = x[:train_size]
    trainy = y[:train_size]
    testx = x[train_size:x.shape[0]]
    testy = y[train_size:x.shape[0]]
    return trainx, trainy, testx, testy


def set_random_seed(seed):
    """
    统一设置所有随机数生成器的种子，以确保实验的可复现性。

    同时设置 Python 内置 random 模块、NumPy、PyTorch CPU 和 CUDA 的随机种子，
    并启用 CuDNN 的确定性模式。

    Args:
        seed(int): 随机种子数值。
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True  # 确保 CuDNN 每次返回确定性结果
