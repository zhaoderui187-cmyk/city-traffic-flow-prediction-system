"""
交通状态预测任务的执行器模块。

本模块实现了 TrafficStateExecutor 类，负责交通状态预测模型的完整训练和评估流程。
主要功能包括：
- 模型的训练与验证循环（支持早停、学习率调度、梯度裁剪等）
- 多种优化器和学习率调度策略的选择
- 灵活的损失函数配置
- 模型的保存与加载（支持按 epoch 保存和最佳模型加载）
- TensorBoard 训练过程可视化
- Ray Tune 超参数搜索集成
"""

import os
import time
import numpy as np
import torch
from logging import getLogger
from torch.utils.tensorboard import SummaryWriter
from libcity.executor.abstract_executor import AbstractExecutor
from libcity.utils import get_evaluator, ensure_dir
from libcity.model import loss
from functools import partial

try:
    from ray import tune
except ImportError:
    # 当未安装 ray[tune] 时，提供一个桩模块，
    # 仅在实际调用 hyper_tune 相关功能时才抛出异常
    class _TuneStub:
        def checkpoint_dir(self, *args, **kwargs):
            raise ImportError("ray[tune] is required only when hyper_tune=True.")

        def report(self, *args, **kwargs):
            raise ImportError("ray[tune] is required only when hyper_tune=True.")

    tune = _TuneStub()


class TrafficStateExecutor(AbstractExecutor):
    """
    交通状态预测任务的执行器。

    继承自 AbstractExecutor，实现了完整的模型训练、验证和测试流程。
    支持多种优化器（Adam、SGD、Adagrad 等）、学习率调度策略（MultiStep、
    CosineAnnealing 等）、梯度裁剪、早停机制以及 Ray Tune 超参数搜索。

    Args:
        config(ConfigParser): 配置对象，包含训练超参数、模型设置和评估配置等。
        model(AbstractModel): 待训练的交通状态预测模型实例。
        data_feature(dict): 数据集特征信息字典，包含归一化器等。
    """

    def __init__(self, config, model, data_feature):
        # 初始化评估器，用于在测试阶段计算评估指标
        self.evaluator = get_evaluator(config)
        self.config = config
        self.data_feature = data_feature
        self.device = self.config.get('device', torch.device('cpu'))  # 计算设备（CPU 或 GPU）
        self.model = model.to(self.device)  # 将模型迁移到指定设备
        self.exp_id = self.config.get('exp_id', None)  # 实验唯一标识

        # 创建模型缓存、评估结果和 TensorBoard 日志的目录
        self.cache_dir = './libcity/cache/{}/model_cache'.format(self.exp_id)
        self.evaluate_res_dir = './libcity/cache/{}/evaluate_cache'.format(self.exp_id)
        self.summary_writer_dir = './libcity/cache/{}/'.format(self.exp_id)
        ensure_dir(self.cache_dir)
        ensure_dir(self.evaluate_res_dir)
        ensure_dir(self.summary_writer_dir)

        # 初始化 TensorBoard 写入器，用于记录训练过程的损失曲线等
        self._writer = SummaryWriter(self.summary_writer_dir)
        self._logger = getLogger()
        self._scaler = self.data_feature.get('scaler')  # 数据归一化器
        # 记录模型结构和参数信息
        self._logger.info(self.model)
        for name, param in self.model.named_parameters():
            self._logger.info(str(name) + '\t' + str(param.shape) + '\t' +
                              str(param.device) + '\t' + str(param.requires_grad))
        total_num = sum([param.nelement() for param in self.model.parameters()])
        self._logger.info('Total parameter numbers: {}'.format(total_num))

        # ---- 训练超参数配置 ----
        self.epochs = self.config.get('max_epoch', 100)  # 最大训练轮数
        self.train_loss = self.config.get('train_loss', 'none')  # 训练损失函数名称
        self.learner = self.config.get('learner', 'adam')  # 优化器名称
        self.learning_rate = self.config.get('learning_rate', 0.01)  # 学习率
        self.weight_decay = self.config.get('weight_decay', 0)  # 权重衰减（L2 正则化）

        # ---- 优化器超参数 ----
        self.lr_beta1 = self.config.get('lr_beta1', 0.9)  # Adam beta1
        self.lr_beta2 = self.config.get('lr_beta2', 0.999)  # Adam beta2
        self.lr_betas = (self.lr_beta1, self.lr_beta2)
        self.lr_alpha = self.config.get('lr_alpha', 0.99)  # RMSprop alpha
        self.lr_epsilon = self.config.get('lr_epsilon', 1e-8)  # 数值稳定性 epsilon
        self.lr_momentum = self.config.get('lr_momentum', 0)  # SGD/RMSprop 动量

        # ---- 学习率调度器超参数 ----
        self.lr_decay = self.config.get('lr_decay', False)  # 是否启用学习率衰减
        self.lr_scheduler_type = self.config.get('lr_scheduler', 'multisteplr')  # 调度器类型
        self.lr_decay_ratio = self.config.get('lr_decay_ratio', 0.1)  # 衰减比例
        self.milestones = self.config.get('steps', [])  # MultiStepLR 的里程碑列表
        self.step_size = self.config.get('step_size', 10)  # StepLR 的步长
        self.lr_lambda = self.config.get('lr_lambda', lambda x: x)  # LambdaLR 的函数
        self.lr_T_max = self.config.get('lr_T_max', 30)  # CosineAnnealingLR 的周期
        self.lr_eta_min = self.config.get('lr_eta_min', 0)  # CosineAnnealingLR 的最小学习率
        self.lr_patience = self.config.get('lr_patience', 10)  # ReduceLROnPlateau 的耐心值
        self.lr_threshold = self.config.get('lr_threshold', 1e-4)  # ReduceLROnPlateau 的阈值

        # ---- 训练控制参数 ----
        self.clip_grad_norm = self.config.get('clip_grad_norm', False)  # 是否进行梯度裁剪
        self.max_grad_norm = self.config.get('max_grad_norm', 1.)  # 梯度裁剪的最大范数
        self.use_early_stop = self.config.get('use_early_stop', False)  # 是否启用早停
        self.patience = self.config.get('patience', 50)  # 早停的耐心值（连续无改善的轮数）
        self.log_every = self.config.get('log_every', 1)  # 每隔多少轮记录一次日志
        self.saved = self.config.get('saved_model', True)  # 是否保存模型
        self.load_best_epoch = self.config.get('load_best_epoch', True)  # 训练结束后是否加载最佳模型
        self.hyper_tune = self.config.get('hyper_tune', False)  # 是否启用 Ray Tune 超参数搜索

        self.output_dim = self.config.get('output_dim', 1)  # 模型输出的特征维度数
        self.optimizer = self._build_optimizer()  # 构建优化器
        self.lr_scheduler = self._build_lr_scheduler()  # 构建学习率调度器
        self._epoch_num = self.config.get('epoch', 0)  # 起始训练轮数（用于断点续训）
        if self._epoch_num > 0:
            self.load_model_with_epoch(self._epoch_num)  # 加载指定 epoch 的模型进行续训
        self.loss_func = self._build_train_loss()  # 构建训练损失函数

    def save_model(self, cache_name):
        """
        将当前模型的状态字典和优化器状态保存到指定文件。

        保存内容包括模型的权重参数（state_dict）和优化器的内部状态，
        以便后续加载恢复训练。

        Args:
            cache_name(str): 模型保存文件的完整路径。
        """
        ensure_dir(self.cache_dir)
        self._logger.info("Saved model at " + cache_name)
        torch.save((self.model.state_dict(), self.optimizer.state_dict()), cache_name)

    def load_model(self, cache_name):
        """
        从指定文件加载模型权重和优化器状态。

        Args:
            cache_name(str): 模型缓存文件的完整路径。
        """
        self._logger.info("Loaded model at " + cache_name)
        model_state, optimizer_state = torch.load(cache_name)
        self.model.load_state_dict(model_state)
        self.optimizer.load_state_dict(optimizer_state)

    def save_model_with_epoch(self, epoch):
        """
        保存指定训练轮次的模型，包括模型权重、优化器状态和 epoch 编号。

        保存文件名格式为：模型名_数据集名_epoch编号.tar

        Args:
            epoch(int): 当前训练轮次编号。

        Returns:
            str: 保存的模型文件路径。
        """
        ensure_dir(self.cache_dir)
        config = dict()
        config['model_state_dict'] = self.model.state_dict()
        config['optimizer_state_dict'] = self.optimizer.state_dict()
        config['epoch'] = epoch
        model_path = self.cache_dir + '/' + self.config['model'] + '_' + self.config['dataset'] + '_epoch%d.tar' % epoch
        torch.save(config, model_path)
        self._logger.info("Saved model at {}".format(epoch))
        return model_path

    def load_model_with_epoch(self, epoch):
        """
        加载指定训练轮次的模型，恢复模型权重和优化器状态。

        Args:
            epoch(int): 要加载的训练轮次编号。

        Raises:
            AssertionError: 当指定 epoch 的模型文件不存在时抛出。
        """
        model_path = self.cache_dir + '/' + self.config['model'] + '_' + self.config['dataset'] + '_epoch%d.tar' % epoch
        assert os.path.exists(model_path), 'Weights at epoch %d not found' % epoch
        checkpoint = torch.load(model_path, map_location='cpu')
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self._logger.info("Loaded model at {}".format(epoch))

    def _build_optimizer(self):
        """
        根据配置中的 'learner' 参数构建并返回对应的 PyTorch 优化器。

        支持的优化器类型：
        - adam: Adam 优化器（默认）
        - sgd: 随机梯度下降优化器
        - adagrad: Adagrad 自适应学习率优化器
        - rmsprop: RMSprop 优化器
        - sparse_adam: 适用于稀疏梯度的 Adam 优化器

        Returns:
            torch.optim.Optimizer: 构建好的优化器实例。
        """
        self._logger.info('You select `{}` optimizer.'.format(self.learner.lower()))
        if self.learner.lower() == 'adam':
            optimizer = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate,
                                         eps=self.lr_epsilon, betas=self.lr_betas, weight_decay=self.weight_decay)
        elif self.learner.lower() == 'sgd':
            optimizer = torch.optim.SGD(self.model.parameters(), lr=self.learning_rate,
                                        momentum=self.lr_momentum, weight_decay=self.weight_decay)
        elif self.learner.lower() == 'adagrad':
            optimizer = torch.optim.Adagrad(self.model.parameters(), lr=self.learning_rate,
                                            eps=self.lr_epsilon, weight_decay=self.weight_decay)
        elif self.learner.lower() == 'rmsprop':
            optimizer = torch.optim.RMSprop(self.model.parameters(), lr=self.learning_rate,
                                            alpha=self.lr_alpha, eps=self.lr_epsilon,
                                            momentum=self.lr_momentum, weight_decay=self.weight_decay)
        elif self.learner.lower() == 'sparse_adam':
            optimizer = torch.optim.SparseAdam(self.model.parameters(), lr=self.learning_rate,
                                               eps=self.lr_epsilon, betas=self.lr_betas)
        else:
            self._logger.warning('Received unrecognized optimizer, set default Adam optimizer')
            optimizer = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate,
                                         eps=self.lr_epsilon, weight_decay=self.weight_decay)
        return optimizer

    def _build_lr_scheduler(self):
        """
        根据配置中的 'lr_scheduler' 参数构建并返回对应的 PyTorch 学习率调度器。

        仅当 lr_decay 为 True 时才启用学习率衰减。支持的调度器类型：
        - multisteplr: 在指定里程碑处按比例衰减学习率（默认）
        - steplr: 每隔固定步数衰减学习率
        - exponentiallr: 指数衰减
        - cosineannealinglr: 余弦退火衰减
        - lambdalr: 自定义 Lambda 函数衰减
        - reducelronplateau: 当验证损失不再下降时自动衰减

        Returns:
            torch.optim.lr_scheduler 或 None: 学习率调度器实例，若未启用衰减则返回 None。
        """
        if self.lr_decay:
            self._logger.info('You select `{}` lr_scheduler.'.format(self.lr_scheduler_type.lower()))
            if self.lr_scheduler_type.lower() == 'multisteplr':
                lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(
                    self.optimizer, milestones=self.milestones, gamma=self.lr_decay_ratio)
            elif self.lr_scheduler_type.lower() == 'steplr':
                lr_scheduler = torch.optim.lr_scheduler.StepLR(
                    self.optimizer, step_size=self.step_size, gamma=self.lr_decay_ratio)
            elif self.lr_scheduler_type.lower() == 'exponentiallr':
                lr_scheduler = torch.optim.lr_scheduler.ExponentialLR(
                    self.optimizer, gamma=self.lr_decay_ratio)
            elif self.lr_scheduler_type.lower() == 'cosineannealinglr':
                lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    self.optimizer, T_max=self.lr_T_max, eta_min=self.lr_eta_min)
            elif self.lr_scheduler_type.lower() == 'lambdalr':
                lr_scheduler = torch.optim.lr_scheduler.LambdaLR(
                    self.optimizer, lr_lambda=self.lr_lambda)
            elif self.lr_scheduler_type.lower() == 'reducelronplateau':
                lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                    self.optimizer, mode='min', patience=self.lr_patience,
                    factor=self.lr_decay_ratio, threshold=self.lr_threshold)
            else:
                self._logger.warning('Received unrecognized lr_scheduler, '
                                     'please check the parameter `lr_scheduler`.')
                lr_scheduler = None
        else:
            lr_scheduler = None
        return lr_scheduler

    def _build_train_loss(self):
        """
        根据配置中的 'train_loss' 参数构建训练损失函数。

        如果 train_loss 为 'none'，则返回 None，训练时将使用模型自定义的
        calculate_loss 方法。支持的损失函数类型包括：
        - mae: 平均绝对误差
        - mse: 均方误差
        - rmse: 均方根误差
        - mape: 平均绝对百分比误差
        - logcosh: Log-Cosh 损失
        - huber: Huber 损失
        - quantile: 分位数损失
        - masked_*: 带掩码的对应损失（排除值为0的数据点）
        - r2: R2 决定系数
        - evar: 解释方差得分

        Returns:
            function 或 None: 损失函数（接收 batch 字典作为输入），或 None 表示使用模型内置损失。
        """
        if self.train_loss.lower() == 'none':
            self._logger.warning('Received none train loss func and will use the loss func defined in the model.')
            return None
        if self.train_loss.lower() not in ['mae', 'mse', 'rmse', 'mape', 'logcosh', 'huber', 'quantile', 'masked_mae',
                                           'masked_mse', 'masked_rmse', 'masked_mape', 'r2', 'evar']:
            self._logger.warning('Received unrecognized train loss function, set default mae loss func.')
        else:
            self._logger.info('You select `{}` as train loss function.'.format(self.train_loss.lower()))

        def func(batch):
            y_true = batch['y']  # 真实标签
            y_predicted = self.model.predict(batch)  # 模型预测值
            # 将归一化后的数据逆变换回原始尺度
            y_true = self._scaler.inverse_transform(y_true[..., :self.output_dim])
            y_predicted = self._scaler.inverse_transform(y_predicted[..., :self.output_dim])
            if self.train_loss.lower() == 'mae':
                lf = loss.masked_mae_torch
            elif self.train_loss.lower() == 'mse':
                lf = loss.masked_mse_torch
            elif self.train_loss.lower() == 'rmse':
                lf = loss.masked_rmse_torch
            elif self.train_loss.lower() == 'mape':
                lf = loss.masked_mape_torch
            elif self.train_loss.lower() == 'logcosh':
                lf = loss.log_cosh_loss
            elif self.train_loss.lower() == 'huber':
                lf = loss.huber_loss
            elif self.train_loss.lower() == 'quantile':
                lf = loss.quantile_loss
            elif self.train_loss.lower() == 'masked_mae':
                lf = partial(loss.masked_mae_torch, null_val=0)
            elif self.train_loss.lower() == 'masked_mse':
                lf = partial(loss.masked_mse_torch, null_val=0)
            elif self.train_loss.lower() == 'masked_rmse':
                lf = partial(loss.masked_rmse_torch, null_val=0)
            elif self.train_loss.lower() == 'masked_mape':
                lf = partial(loss.masked_mape_torch, null_val=0)
            elif self.train_loss.lower() == 'r2':
                lf = loss.r2_score_torch
            elif self.train_loss.lower() == 'evar':
                lf = loss.explained_variance_score_torch
            else:
                lf = loss.masked_mae_torch
            return lf(y_predicted, y_true)
        return func

    def evaluate(self, test_dataloader):
        """
        使用已训练好的模型在测试数据集上进行评估。

        遍历测试数据集的所有批次，获取模型预测结果，将其逆归一化后
        与真实标签一起收集到评估器中。最终将预测结果保存为 .npz 文件，
        并通过评估器计算各项评估指标。

        Args:
            test_dataloader(torch.Dataloader): 测试数据加载器。

        Returns:
            dict 或 pd.DataFrame: 包含各项评估指标结果的字典或 DataFrame。
        """
        self._logger.info('Start evaluating ...')
        with torch.no_grad():
            self.model.eval()  # 切换到评估模式（关闭 Dropout 和 BatchNorm 的训练行为）
            y_truths = []
            y_preds = []
            for batch in test_dataloader:
                batch.to_tensor(self.device)
                output = self.model.predict(batch)  # 模型前向预测
                # 将归一化的数据逆变换回原始尺度
                y_true = self._scaler.inverse_transform(batch['y'][..., :self.output_dim])
                y_pred = self._scaler.inverse_transform(output[..., :self.output_dim])
                y_truths.append(y_true.cpu().numpy())
                y_preds.append(y_pred.cpu().numpy())
            # 在批次维度上拼接所有预测结果
            y_preds = np.concatenate(y_preds, axis=0)
            y_truths = np.concatenate(y_truths, axis=0)
            outputs = {'prediction': y_preds, 'truth': y_truths}
            # 生成带时间戳的文件名，保存预测结果
            filename = \
                time.strftime("%Y_%m_%d_%H_%M_%S", time.localtime(time.time())) + '_' \
                + self.config['model'] + '_' + self.config['dataset'] + '_predictions.npz'
            np.savez_compressed(os.path.join(self.evaluate_res_dir, filename), **outputs)
            # 通过评估器计算各项指标
            self.evaluator.clear()
            self.evaluator.collect({'y_true': torch.tensor(y_truths), 'y_pred': torch.tensor(y_preds)})
            test_result = self.evaluator.save_result(self.evaluate_res_dir)
            return test_result

    def train(self, train_dataloader, eval_dataloader):
        """
        执行模型的完整训练流程。

        在每个 epoch 中依次执行训练和验证，记录训练时间和损失值。
        支持学习率调度、TensorBoard 日志记录、早停机制、
        最佳模型保存和 Ray Tune 超参数搜索等特性。

        Args:
            train_dataloader(torch.Dataloader): 训练数据加载器。
            eval_dataloader(torch.Dataloader): 验证数据加载器。

        Returns:
            float: 训练过程中验证集上的最小损失值。
        """
        self._logger.info('Start training ...')
        min_val_loss = float('inf')  # 记录最小验证损失
        wait = 0  # 早停计数器：记录连续未改善的轮数
        best_epoch = 0  # 最佳 epoch 编号
        train_time = []  # 记录每轮训练耗时
        eval_time = []  # 记录每轮验证耗时
        num_batches = len(train_dataloader)
        self._logger.info("num_batches:{}".format(num_batches))

        for epoch_idx in range(self._epoch_num, self.epochs):
            # ---- 训练阶段 ----
            start_time = time.time()
            losses = self._train_epoch(train_dataloader, epoch_idx, self.loss_func)
            t1 = time.time()
            train_time.append(t1 - start_time)
            self._writer.add_scalar('training loss', np.mean(losses), epoch_idx)  # 记录训练损失到 TensorBoard
            self._logger.info("epoch complete!")

            # ---- 验证阶段 ----
            self._logger.info("evaluating now!")
            t2 = time.time()
            val_loss = self._valid_epoch(eval_dataloader, epoch_idx, self.loss_func)
            end_time = time.time()
            eval_time.append(end_time - t2)

            # ---- 学习率调度 ----
            if self.lr_scheduler is not None:
                if self.lr_scheduler_type.lower() == 'reducelronplateau':
                    self.lr_scheduler.step(val_loss)  # ReduceLROnPlateau 需要传入验证损失
                else:
                    self.lr_scheduler.step()

            # ---- 日志记录 ----
            if (epoch_idx % self.log_every) == 0:
                log_lr = self.optimizer.param_groups[0]['lr']
                message = 'Epoch [{}/{}] train_loss: {:.4f}, val_loss: {:.4f}, lr: {:.6f}, {:.2f}s'.\
                    format(epoch_idx, self.epochs, np.mean(losses), val_loss, log_lr, (end_time - start_time))
                self._logger.info(message)

            # ---- Ray Tune 超参数搜索 ----
            if self.hyper_tune:
                with tune.checkpoint_dir(step=epoch_idx) as checkpoint_dir:
                    path = os.path.join(checkpoint_dir, "checkpoint")
                    self.save_model(path)
                tune.report(loss=val_loss)  # 向 Ray Tune 报告当前验证损失

            # ---- 最佳模型保存与早停判断 ----
            if val_loss < min_val_loss:
                wait = 0  # 验证损失改善，重置早停计数器
                if self.saved:
                    model_file_name = self.save_model_with_epoch(epoch_idx)
                    self._logger.info('Val loss decrease from {:.4f} to {:.4f}, '
                                      'saving to {}'.format(min_val_loss, val_loss, model_file_name))
                min_val_loss = val_loss
                best_epoch = epoch_idx
            else:
                wait += 1  # 验证损失未改善，累加早停计数器
                if wait == self.patience and self.use_early_stop:
                    self._logger.warning('Early stopping at epoch: %d' % epoch_idx)
                    break
        # 记录训练和验证的平均耗时统计
        if len(train_time) > 0:
            self._logger.info('Trained totally {} epochs, average train time is {:.3f}s, '
                              'average eval time is {:.3f}s'.
                              format(len(train_time), sum(train_time) / len(train_time),
                                     sum(eval_time) / len(eval_time)))
        if self.load_best_epoch:
            self.load_model_with_epoch(best_epoch)  # 训练结束后加载最佳模型
        return min_val_loss

    def _train_epoch(self, train_dataloader, epoch_idx, loss_func=None):
        """
        执行模型一个训练轮次（epoch）的完整前向传播和反向传播过程。

        遍历训练数据加载器中的所有批次，依次执行：梯度清零、前向传播计算损失、
        反向传播计算梯度、（可选的）梯度裁剪、更新模型参数。

        Args:
            train_dataloader: 训练数据加载器，提供训练批次数据。
            epoch_idx(int): 当前训练轮次编号。
            loss_func(function, optional): 损失函数，接收 batch 作为输入返回损失值。
                若为 None，则使用模型自定义的 calculate_loss 方法。

        Returns:
            list: 每个训练批次的损失值列表。
        """
        self.model.train()  # 切换到训练模式（启用 Dropout 和 BatchNorm 的训练行为）
        loss_func = loss_func if loss_func is not None else self.model.calculate_loss
        losses = []
        for batch in train_dataloader:
            self.optimizer.zero_grad()  # 清除上一轮的梯度
            batch.to_tensor(self.device)  # 将批次数据迁移到计算设备
            loss = loss_func(batch)  # 前向传播，计算损失
            self._logger.debug(loss.item())
            losses.append(loss.item())
            loss.backward()  # 反向传播，计算梯度
            if self.clip_grad_norm:
                # 对梯度进行范数裁剪，防止梯度爆炸
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
            self.optimizer.step()  # 更新模型参数
        return losses

    def _valid_epoch(self, eval_dataloader, epoch_idx, loss_func=None):
        """
        执行模型一个验证轮次（epoch）的前向传播过程。

        遍历验证数据加载器中的所有批次，计算损失值但不进行梯度更新。
        最终返回所有批次的平均损失值，并记录到 TensorBoard。

        Args:
            eval_dataloader: 验证数据加载器，提供验证批次数据。
            epoch_idx(int): 当前训练轮次编号。
            loss_func(function, optional): 损失函数，接收 batch 作为输入返回损失值。
                若为 None，则使用模型自定义的 calculate_loss 方法。

        Returns:
            float: 验证集上所有批次的平均损失值。
        """
        with torch.no_grad():  # 禁用梯度计算，减少内存消耗
            self.model.eval()  # 切换到评估模式
            loss_func = loss_func if loss_func is not None else self.model.calculate_loss
            losses = []
            for batch in eval_dataloader:
                batch.to_tensor(self.device)
                loss = loss_func(batch)
                self._logger.debug(loss.item())
                losses.append(loss.item())
            mean_loss = np.mean(losses)  # 计算平均验证损失
            self._writer.add_scalar('eval loss', mean_loss, epoch_idx)  # 记录到 TensorBoard
            return mean_loss
