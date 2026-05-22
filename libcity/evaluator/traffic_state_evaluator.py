"""
交通状态预测任务的评估器模块。

本模块实现了 TrafficStateEvaluator 类，用于对交通状态预测模型的预测结果
进行多指标、多时间步的评估。支持的评估指标包括 MAE、MSE、RMSE、MAPE 及其
带掩码版本，以及 R2 和 EVAR 等。支持两种评估模式：
- single 模式：对每个时间步单独计算评估指标。
- average 模式：对从第1步到第i步的所有预测取平均后计算评估指标。
评估结果可保存为 JSON 和/或 CSV 格式。
"""

import os
import json
import datetime
import pandas as pd
from libcity.utils import ensure_dir
from libcity.model import loss
from logging import getLogger
from libcity.evaluator.abstract_evaluator import AbstractEvaluator


class TrafficStateEvaluator(AbstractEvaluator):
    """
    交通状态预测任务的评估器。

    继承自 AbstractEvaluator，实现了针对交通状态预测场景的评估逻辑。
    通过 collect() 方法逐批收集预测结果，通过 evaluate() 方法汇总计算各指标，
    通过 save_result() 方法将结果保存为文件。

    Args:
        config(ConfigParser): 配置对象，包含以下关键字段：
            - metrics(list): 需要计算的评估指标列表，如 ['MAE', 'RMSE']。
            - save_mode(list): 结果保存格式列表，如 ['csv', 'json']。
            - evaluator_mode(str): 评估模式，'single'（单步评估）或 'average'（累计平均评估）。
            - mask_val: 掩码值，用于 masked_* 系列指标中排除特定值（如0值）。
    """

    def __init__(self, config):
        self.metrics = config.get('metrics', ['MAE'])  # 评估指标列表
        # 支持的全部评估指标
        self.allowed_metrics = ['MAE', 'MSE', 'RMSE', 'MAPE', 'masked_MAE', 'masked_MSE', 'masked_RMSE', 'masked_MAPE',
                                'R2', 'EVAR']
        self.save_modes = config.get('save_mode', ['csv', 'json'])  # 结果保存格式
        self.mode = config.get('evaluator_mode', 'single')  # 评估模式: 'single' 或 'average'
        self.mask_val = config.get('mask_val', None)  # 掩码值，用于排除特定数据点
        self.config = config
        self.len_timeslots = 0  # 预测时间步数，由 collect() 方法设置
        self.result = {}  # 汇总后的各指标最终结果
        self.intermediate_result = {}  # 各指标在每个 batch 上的中间结果列表
        self._check_config()
        self._logger = getLogger()

    def _check_config(self):
        """
        校验配置中的评估指标是否合法。

        Raises:
            TypeError: 当 metrics 不是列表类型时抛出。
            ValueError: 当 metrics 中包含不支持的指标时抛出。
        """
        if not isinstance(self.metrics, list):
            raise TypeError('Evaluator type is not list')
        for metric in self.metrics:
            if metric not in self.allowed_metrics:
                raise ValueError('the metric {} is not allowed in TrafficStateEvaluator'.format(str(metric)))

    def collect(self, batch):
        """
        收集一个批次的预测结果和真实标签，按时间步和指标计算中间评估值。

        对于每个时间步 i（从1开始），根据评估模式计算对应指标：
        - average 模式: 使用第1步到第i步的所有预测（y_pred[:, :i]）进行计算。
        - single 模式: 仅使用第i步的预测（y_pred[:, i-1]）进行计算。
        计算结果以 '指标名@时间步' 为键暂存到 intermediate_result 字典中。

        Args:
            batch(dict): 输入数据字典，包含两个键：
                - y_true(np.ndarray 或 torch.Tensor): 真实标签，形状为
                  (batch_size, timeslots, ..., feature_dim)。
                - y_pred(np.ndarray 或 torch.Tensor): 模型预测值，形状与 y_true 相同。
        """
        if not isinstance(batch, dict):
            raise TypeError('evaluator.collect input is not a dict of user')
        y_true = batch['y_true']  # 真实标签张量
        y_pred = batch['y_pred']  # 预测值张量
        if y_true.shape != y_pred.shape:
            raise ValueError("batch['y_true'].shape is not equal to batch['y_pred'].shape")
        self.len_timeslots = y_true.shape[1]  # 获取预测的时间步数
        # 初始化各指标在各时间步的中间结果列表
        for i in range(1, self.len_timeslots + 1):
            for metric in self.metrics:
                if metric + '@' + str(i) not in self.intermediate_result:
                    self.intermediate_result[metric + '@' + str(i)] = []
        if self.mode.lower() == 'average':
            # average 模式：对第1步到第i步的预测取平均后计算指标
            for i in range(1, self.len_timeslots + 1):
                for metric in self.metrics:
                    if metric == 'masked_MAE':
                        self.intermediate_result[metric + '@' + str(i)].append(
                            loss.masked_mae_torch(y_pred[:, :i], y_true[:, :i], 0,
                                                  mask_val=self.mask_val).item())
                    elif metric == 'masked_MSE':
                        self.intermediate_result[metric + '@' + str(i)].append(
                            loss.masked_mse_torch(y_pred[:, :i], y_true[:, :i], 0,
                                                  mask_val=self.mask_val).item())
                    elif metric == 'masked_RMSE':
                        self.intermediate_result[metric + '@' + str(i)].append(
                            loss.masked_rmse_torch(y_pred[:, :i], y_true[:, :i], 0,
                                                  mask_val=self.mask_val).item())
                    elif metric == 'masked_MAPE':
                        self.intermediate_result[metric + '@' + str(i)].append(
                            loss.masked_mape_torch(y_pred[:, :i], y_true[:, :i], 0,
                                                  mask_val=self.mask_val).item())
                    elif metric == 'MAE':
                        self.intermediate_result[metric + '@' + str(i)].append(
                            loss.masked_mae_torch(y_pred[:, :i], y_true[:, :i]).item())
                    elif metric == 'MSE':
                        self.intermediate_result[metric + '@' + str(i)].append(
                            loss.masked_mse_torch(y_pred[:, :i], y_true[:, :i]).item())
                    elif metric == 'RMSE':
                        self.intermediate_result[metric + '@' + str(i)].append(
                            loss.masked_rmse_torch(y_pred[:, :i], y_true[:, :i]).item())
                    elif metric == 'MAPE':
                        self.intermediate_result[metric + '@' + str(i)].append(
                            loss.masked_mape_torch(y_pred[:, :i], y_true[:, :i]).item())
                    elif metric == 'R2':
                        self.intermediate_result[metric + '@' + str(i)].append(
                            loss.r2_score_torch(y_pred[:, :i], y_true[:, :i]).item())
                    elif metric == 'EVAR':
                        self.intermediate_result[metric + '@' + str(i)].append(
                            loss.explained_variance_score_torch(y_pred[:, :i], y_true[:, :i]).item())
        elif self.mode.lower() == 'single':
            # single 模式：仅对第i个时间步的预测单独计算指标
            for i in range(1, self.len_timeslots + 1):
                for metric in self.metrics:
                    if metric == 'masked_MAE':
                        self.intermediate_result[metric + '@' + str(i)].append(
                            loss.masked_mae_torch(y_pred[:, i - 1], y_true[:, i - 1], 0,
                                                  mask_val=self.mask_val).item())
                    elif metric == 'masked_MSE':
                        self.intermediate_result[metric + '@' + str(i)].append(
                            loss.masked_mse_torch(y_pred[:, i - 1], y_true[:, i - 1], 0,
                                                  mask_val=self.mask_val).item())
                    elif metric == 'masked_RMSE':
                        self.intermediate_result[metric + '@' + str(i)].append(
                            loss.masked_rmse_torch(y_pred[:, i - 1], y_true[:, i - 1], 0,
                                                  mask_val=self.mask_val).item())
                    elif metric == 'masked_MAPE':
                        self.intermediate_result[metric + '@' + str(i)].append(
                            loss.masked_mape_torch(y_pred[:, i - 1], y_true[:, i - 1], 0,
                                                  mask_val=self.mask_val).item())
                    elif metric == 'MAE':
                        self.intermediate_result[metric + '@' + str(i)].append(
                            loss.masked_mae_torch(y_pred[:, i - 1], y_true[:, i - 1]).item())
                    elif metric == 'MSE':
                        self.intermediate_result[metric + '@' + str(i)].append(
                            loss.masked_mse_torch(y_pred[:, i - 1], y_true[:, i - 1]).item())
                    elif metric == 'RMSE':
                        self.intermediate_result[metric + '@' + str(i)].append(
                            loss.masked_rmse_torch(y_pred[:, i - 1], y_true[:, i - 1]).item())
                    elif metric == 'MAPE':
                        self.intermediate_result[metric + '@' + str(i)].append(
                            loss.masked_mape_torch(y_pred[:, i - 1], y_true[:, i - 1]).item())
                    elif metric == 'R2':
                        self.intermediate_result[metric + '@' + str(i)].append(
                            loss.r2_score_torch(y_pred[:, i - 1], y_true[:, i - 1]).item())
                    elif metric == 'EVAR':
                        self.intermediate_result[metric + '@' + str(i)].append(
                            loss.explained_variance_score_torch(y_pred[:, i - 1], y_true[:, i - 1]).item())
        else:
            raise ValueError('Error parameter evaluator_mode={}, please set `single` or `average`.'.format(self.mode))

    def evaluate(self):
        """
        汇总所有批次的中间结果，计算各指标在各时间步上的平均值。

        将 intermediate_result 中每个 '指标@时间步' 键对应的列表求平均，
        存入 result 字典中。

        Returns:
            dict: 包含各项评估指标最终结果的字典，键格式为 '指标名@时间步'，
                  值为该指标在该时间步上所有批次的平均值。
        """
        for i in range(1, self.len_timeslots + 1):
            for metric in self.metrics:
                # 对同一指标同一时间步上所有 batch 的结果取平均
                self.result[metric + '@' + str(i)] = sum(self.intermediate_result[metric + '@' + str(i)]) / \
                                                     len(self.intermediate_result[metric + '@' + str(i)])
        return self.result

    def save_result(self, save_path, filename=None):
        """
        将评估结果保存到指定目录的文件中。

        支持 JSON 和 CSV 两种保存格式：
        - JSON 格式: 保存为键值对形式的字典，便于程序读取。
        - CSV 格式: 以时间步为行、指标为列生成表格，便于人工查看。

        Args:
            save_path(str): 评估结果的保存目录路径。
            filename(str, optional): 保存文件名。若未指定，则自动生成包含
                时间戳、模型名和数据集名的文件名。

        Returns:
            pd.DataFrame 或 dict: CSV 模式下返回 DataFrame 对象，否则返回空字典。
        """
        self._logger.info('Note that you select the {} mode to evaluate!'.format(self.mode))
        self.evaluate()  # 先汇总计算最终结果
        ensure_dir(save_path)
        if filename is None:
            # 自动生成包含时间戳的文件名
            filename = datetime.datetime.now().strftime('%Y_%m_%d_%H_%M_%S') + '_' + \
                       self.config['model'] + '_' + self.config['dataset']

        # 保存为 JSON 格式
        if 'json' in self.save_modes:
            self._logger.info('Evaluate result is ' + json.dumps(self.result))
            with open(os.path.join(save_path, '{}.json'.format(filename)), 'w') as f:
                json.dump(self.result, f)
            self._logger.info('Evaluate result is saved at ' +
                              os.path.join(save_path, '{}.json'.format(filename)))

        # 保存为 CSV 格式
        dataframe = {}
        if 'csv' in self.save_modes:
            for metric in self.metrics:
                dataframe[metric] = []
            # 按时间步顺序收集各指标的评估结果
            for i in range(1, self.len_timeslots + 1):
                for metric in self.metrics:
                    dataframe[metric].append(self.result[metric + '@' + str(i)])
            dataframe = pd.DataFrame(dataframe, index=range(1, self.len_timeslots + 1))  # 行索引为时间步编号
            dataframe.to_csv(os.path.join(save_path, '{}.csv'.format(filename)), index=False)
            self._logger.info('Evaluate result is saved at ' +
                              os.path.join(save_path, '{}.csv'.format(filename)))
            self._logger.info("\n" + str(dataframe))
        return dataframe

    def clear(self):
        """
        清除所有已收集的评估数据，将结果字典和中间结果字典重置为空。

        在每次新的评估流程开始前调用，以排除之前评估数据的干扰。
        """
        self.result = {}
        self.intermediate_result = {}
