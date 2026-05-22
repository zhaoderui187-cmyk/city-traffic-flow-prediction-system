"""
损失函数与评估指标模块。

本文件提供了交通预测任务中常用的各种损失函数和评估指标，包括：
- 掩码损失函数：在计算损失时忽略无效值（如零值或 NaN），避免对模型训练产生干扰。
  包括掩码 MAE（Masked MAE）、掩码 MSE（Masked MSE）、掩码 RMSE（Masked RMSE）、
  掩码 MAPE（Masked MAPE）等。
- 基础损失函数：如 Huber Loss、Smooth L1 Loss、Quantile Loss、Log-Cosh Loss 等。
- 评估指标：如 R2 Score（决定系数）、Explained Variance Score（解释方差）。

同时提供了 PyTorch 版本（后缀 _torch）和 NumPy 版本（后缀 _np）的实现，
以适配不同的计算场景。
"""
import torch
import numpy as np
from sklearn.metrics import r2_score, explained_variance_score


def masked_mae_loss(y_pred, y_true):
    """
    基于掩码的平均绝对误差（MAE）损失函数。

    对真实值为零的位置进行掩码处理，避免零值对损失的贡献。
    通过归一化掩码确保有效值的损失权重均衡。

    Args:
        y_pred (torch.Tensor): 模型预测值。
        y_true (torch.Tensor): 真实标签值。

    Returns:
        torch.Tensor: 标量损失值。
    """
    mask = (y_true != 0).float()  # 构建掩码：真实值非零的位置为1，零值位置为0
    mask /= mask.mean()  # 归一化掩码，使有效值的平均权重为1
    loss = torch.abs(y_pred - y_true)  # 计算绝对误差
    loss = loss * mask  # 应用掩码，忽略零值位置
    # trick for nans: 将 NaN 值替换为0，防止梯度计算出错
    # https://discuss.pytorch.org/t/how-to-set-nan-in-tensor-to-0/3918/3
    loss[loss != loss] = 0  # NaN != NaN 为 True，借此识别并清除 NaN
    return loss.mean()


def masked_mae_torch(preds, labels, null_val=np.nan, reduce=True, mask_val=None):
    """
    PyTorch 版本的掩码平均绝对误差（MAE）。

    支持自定义无效值和最小掩码阈值，可以灵活地排除不需要参与计算的样本。
    将接近零的标签值置零，避免在归一化时产生数值问题。

    Args:
        preds (torch.Tensor): 模型预测值。
        labels (torch.Tensor): 真实标签值。
        null_val (float): 无效值标记，默认为 NaN。若为 NaN 则掩码 NaN 位置，
            否则掩码等于 null_val 的位置。
        reduce (bool): 是否对结果取均值。若为 False 则返回逐元素损失。
        mask_val (float): 最小掩码阈值，低于该值的标签位置也会被掩码。

    Returns:
        torch.Tensor: 若 reduce=True 返回标量均值损失，否则返回逐元素损失张量。
    """
    labels[torch.abs(labels) < 1e-4] = 0  # 将接近零的标签值置零，防止数值不稳定
    if np.isnan(null_val):
        mask = ~torch.isnan(labels)  # 掩码掉 NaN 位置
    else:
        mask = labels.ne(null_val)  # 掩码掉等于 null_val 的位置
    if mask_val:
        mask &= labels.ge(mask_val)  # 额外掩码掉低于 mask_val 的位置
    mask = mask.float()
    mask /= torch.mean(mask)  # 归一化掩码
    mask = torch.where(torch.isnan(mask), torch.zeros_like(mask), mask)  # 处理全零掩码产生的 NaN
    loss = torch.abs(torch.sub(preds, labels))  # 计算绝对误差
    loss = loss * mask  # 应用掩码
    loss = torch.where(torch.isnan(loss), torch.zeros_like(loss), loss)  # 清除残留 NaN
    if reduce:
        return torch.mean(loss)
    else:
        return loss


def log_cosh_loss(preds, labels):
    """
    Log-Cosh 损失函数。

    类似于 Huber Loss，在误差较小时近似于 MSE，误差较大时近似于 MAE，
    且处处可导，数值稳定性好。

    Args:
        preds (torch.Tensor): 模型预测值。
        labels (torch.Tensor): 真实标签值。

    Returns:
        torch.Tensor: 标量损失值。
    """
    loss = torch.log(torch.cosh(preds - labels))  # log(cosh(x)) 在 x 较小时约等于 x^2/2
    return torch.mean(loss)


def huber_loss(preds, labels, delta=1.0):
    """
    Huber 损失函数。

    结合了 MSE 和 MAE 的优点：当残差小于 delta 时使用平方损失（对小误差敏感），
    当残差大于 delta 时使用线性损失（对大误差/异常值鲁棒）。

    Args:
        preds (torch.Tensor): 模型预测值。
        labels (torch.Tensor): 真实标签值。
        delta (float): 损失函数的转折点阈值，默认为 1.0。

    Returns:
        torch.Tensor: 标量损失值。
    """
    residual = torch.abs(preds - labels)
    condition = torch.le(residual, delta)  # 判断残差是否小于等于 delta
    small_res = 0.5 * torch.square(residual)  # 小残差使用二次损失
    large_res = delta * residual - 0.5 * delta * delta  # 大残差使用线性损失
    return torch.mean(torch.where(condition, small_res, large_res))


def quantile_loss(preds, labels, delta=0.25):
    """
    分位数损失函数。

    用于分位数回归，当 delta=0.5 时等价于 MAE。通过调整 delta 可以
    预测不同分位数的值，适用于不确定性估计等场景。

    Args:
        preds (torch.Tensor): 模型预测值。
        labels (torch.Tensor): 真实标签值。
        delta (float): 分位数参数，取值范围 (0, 1)，默认 0.25。

    Returns:
        torch.Tensor: 标量损失值。
    """
    condition = torch.ge(labels, preds)  # 真实值 >= 预测值
    large_res = delta * (labels - preds)  # 欠预测时的惩罚（权重 delta）
    small_res = (1 - delta) * (preds - labels)  # 过预测时的惩罚（权重 1-delta）
    return torch.mean(torch.where(condition, large_res, small_res))


def masked_mape_torch(preds, labels, null_val=np.nan, eps=0, mask_val=None):
    """
    PyTorch 版本的掩码平均绝对百分比误差（MAPE）。

    在计算百分比误差时忽略无效值和零值，避免除零错误。

    Args:
        preds (torch.Tensor): 模型预测值。
        labels (torch.Tensor): 真实标签值。
        null_val (float): 无效值标记，默认为 NaN。
        eps (float): 防止除零的小常数，默认为 0。
        mask_val (float): 最小掩码阈值。

    Returns:
        torch.Tensor: 标量 MAPE 损失值。
    """
    labels[torch.abs(labels) < 1e-4] = 0  # 将接近零的标签值置零
    if np.isnan(null_val) and eps != 0:
        # 使用 eps 防止除零，快速路径
        loss = torch.abs((preds - labels) / (labels + eps))
        return torch.mean(loss)
    if np.isnan(null_val):
        mask = ~torch.isnan(labels)  # 掩码 NaN 位置
    else:
        mask = labels.ne(null_val)
    if mask_val:
        mask &= labels.ge(mask_val)
    mask = mask.float()
    mask /= torch.mean(mask)
    mask = torch.where(torch.isnan(mask), torch.zeros_like(mask), mask)
    loss = torch.abs((preds - labels) / labels)  # 计算百分比误差
    loss = loss * mask
    loss = torch.where(torch.isnan(loss), torch.zeros_like(loss), loss)
    return torch.mean(loss)


def masked_mse_torch(preds, labels, null_val=np.nan, mask_val=None):
    """
    PyTorch 版本的掩码均方误差（MSE）。

    在计算平方误差时忽略无效值，适用于交通预测中存在大量零值或缺失值的场景。

    Args:
        preds (torch.Tensor): 模型预测值。
        labels (torch.Tensor): 真实标签值。
        null_val (float): 无效值标记，默认为 NaN。
        mask_val (float): 最小掩码阈值。

    Returns:
        torch.Tensor: 标量 MSE 损失值。
    """
    labels[torch.abs(labels) < 1e-4] = 0
    if np.isnan(null_val):
        mask = ~torch.isnan(labels)
    else:
        mask = labels.ne(null_val)
    if mask_val:
        mask &= labels.ge(mask_val)
    mask = mask.float()
    mask /= torch.mean(mask)
    mask = torch.where(torch.isnan(mask), torch.zeros_like(mask), mask)
    loss = torch.square(torch.sub(preds, labels))  # 计算平方误差
    loss = loss * mask
    loss = torch.where(torch.isnan(loss), torch.zeros_like(loss), loss)
    return torch.mean(loss)


def masked_rmse_torch(preds, labels, null_val=np.nan, mask_val=None):
    """
    PyTorch 版本的掩码均方根误差（RMSE）。

    对掩码 MSE 取平方根得到，与原始数据具有相同的量纲，更直观地反映预测误差。

    Args:
        preds (torch.Tensor): 模型预测值。
        labels (torch.Tensor): 真实标签值。
        null_val (float): 无效值标记，默认为 NaN。
        mask_val (float): 最小掩码阈值。

    Returns:
        torch.Tensor: 标量 RMSE 值。
    """
    labels[torch.abs(labels) < 1e-4] = 0
    return torch.sqrt(masked_mse_torch(preds=preds, labels=labels,
                                       null_val=null_val, mask_val=mask_val))


def r2_score_torch(preds, labels):
    """
    PyTorch 版本的 R2 决定系数（R-squared）。

    R2 越接近 1 表示模型预测越准确，R2=0 表示模型等同于预测均值，
    R2<0 表示模型预测效果差于直接预测均值。

    Args:
        preds (torch.Tensor): 模型预测值。
        labels (torch.Tensor): 真实标签值。

    Returns:
        torch.Tensor: 标量 R2 分数。
    """
    preds = preds.cpu().flatten()
    labels = labels.cpu().flatten()
    score = r2_score(labels.numpy(), preds.numpy())
    return torch.tensor(score, dtype=torch.float32)


def explained_variance_score_torch(preds, labels):
    """
    PyTorch 版本的解释方差得分。

    衡量模型对目标变量方差的解释程度，值越接近 1 表示模型越好。
    与 R2 的区别在于不考虑预测值的偏差。

    Args:
        preds (torch.Tensor): 模型预测值。
        labels (torch.Tensor): 真实标签值。

    Returns:
        torch.Tensor: 标量解释方差得分。
    """
    preds = preds.cpu().flatten()
    labels = labels.cpu().flatten()
    score = explained_variance_score(labels.numpy(), preds.numpy())
    return torch.tensor(score, dtype=torch.float32)


def masked_rmse_np(preds, labels, null_val=np.nan):
    """
    NumPy 版本的掩码均方根误差（RMSE）。

    Args:
        preds (np.ndarray): 模型预测值。
        labels (np.ndarray): 真实标签值。
        null_val (float): 无效值标记，默认为 NaN。

    Returns:
        float: RMSE 值。
    """
    return np.sqrt(masked_mse_np(preds=preds, labels=labels,
                                 null_val=null_val))


def masked_mse_np(preds, labels, null_val=np.nan):
    """
    NumPy 版本的掩码均方误差（MSE）。

    Args:
        preds (np.ndarray): 模型预测值。
        labels (np.ndarray): 真实标签值。
        null_val (float): 无效值标记，默认为 NaN。

    Returns:
        float: MSE 值。
    """
    with np.errstate(divide='ignore', invalid='ignore'):
        if np.isnan(null_val):
            mask = ~np.isnan(labels)
        else:
            mask = np.not_equal(labels, null_val)
        mask = mask.astype('float32')
        mask /= np.mean(mask)
        rmse = np.square(np.subtract(preds, labels)).astype('float32')
        rmse = np.nan_to_num(rmse * mask)  # 将 NaN 替换为 0
        return np.mean(rmse)


def masked_mae_np(preds, labels, null_val=np.nan):
    """
    NumPy 版本的掩码平均绝对误差（MAE）。

    Args:
        preds (np.ndarray): 模型预测值。
        labels (np.ndarray): 真实标签值。
        null_val (float): 无效值标记，默认为 NaN。

    Returns:
        float: MAE 值。
    """
    with np.errstate(divide='ignore', invalid='ignore'):
        if np.isnan(null_val):
            mask = ~np.isnan(labels)
        else:
            mask = np.not_equal(labels, null_val)
        mask = mask.astype('float32')
        mask /= np.mean(mask)
        mae = np.abs(np.subtract(preds, labels)).astype('float32')
        mae = np.nan_to_num(mae * mask)
        return np.mean(mae)


def masked_mape_np(preds, labels, null_val=np.nan):
    """
    NumPy 版本的掩码平均绝对百分比误差（MAPE）。

    Args:
        preds (np.ndarray): 模型预测值。
        labels (np.ndarray): 真实标签值。
        null_val (float): 无效值标记，默认为 NaN。

    Returns:
        float: MAPE 值。
    """
    with np.errstate(divide='ignore', invalid='ignore'):
        if np.isnan(null_val):
            mask = ~np.isnan(labels)
        else:
            mask = np.not_equal(labels, null_val)
        mask = mask.astype('float32')
        mask /= np.mean(mask)
        mape = np.abs(np.divide(np.subtract(
            preds, labels).astype('float32'), labels))
        mape = np.nan_to_num(mask * mape)
        return np.mean(mape)


def r2_score_np(preds, labels):
    """
    NumPy 版本的 R2 决定系数。

    Args:
        preds (np.ndarray): 模型预测值。
        labels (np.ndarray): 真实标签值。

    Returns:
        float: R2 分数。
    """
    preds = preds.flatten()
    labels = labels.flatten()
    return r2_score(labels, preds)


def explained_variance_score_np(preds, labels):
    """
    NumPy 版本的解释方差得分。

    Args:
        preds (np.ndarray): 模型预测值。
        labels (np.ndarray): 真实标签值。

    Returns:
        float: 解释方差得分。
    """
    preds = preds.flatten()
    labels = labels.flatten()
    return explained_variance_score(labels, preds)


def smooth_l1_loss(preds, labels, beta=1.0):
    """
    Smooth L1 损失函数（也称为 Huber Loss 的变体）。

    当残差绝对值小于 beta 时使用二次损失，大于 beta 时使用线性损失。
    与标准 Huber Loss 的公式略有不同，但核心思想一致。

    Args:
        preds (torch.Tensor): 模型预测值。
        labels (torch.Tensor): 真实标签值。
        beta (float): 二次/线性损失的切换阈值，默认 1.0。

    Returns:
        torch.Tensor: 标量损失值。
    """
    residual = preds - labels
    abs_residual = torch.abs(residual)
    condition = torch.lt(abs_residual, beta)  # 残差小于 beta 时使用二次损失
    small_res = 0.5 * (residual ** 2 / beta)  # 二次区域
    large_res = abs_residual - (0.5 * beta)   # 线性区域
    return torch.mean(torch.where(condition, small_res, large_res))
