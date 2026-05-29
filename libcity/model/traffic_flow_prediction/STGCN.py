"""
STGCN（Spatio-Temporal Graph Convolutional Network）模型实现。

时空图卷积网络，使用纯卷积架构（无 RNN），通过空间图卷积和
时间因果卷积的交替堆叠捕获交通数据的时空特征。

核心组件：
1. ChebyshevConv：基于 Chebyshev 多项式的图卷积
2. TemporalConv：因果卷积 + GLU 门控机制
3. STConvBlock：空间-时间-空间三明治结构
4. OutputLayer：将特征映射为预测序列

参考论文：Spatio-Temporal Graph Convolutional Networks: A Deep Learning Framework
         for Traffic Forecasting (IJCAI 2018)
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from logging import getLogger

from libcity.model.abstract_traffic_state_model import AbstractTrafficStateModel
from libcity.model import loss


def _compute_laplacian(adj_mx: np.ndarray) -> np.ndarray:
    """计算归一化拉普拉斯矩阵并映射到 [-1, 1]。

    L = I - D^{-1/2} A D^{-1/2}，然后 L_hat = 2L/lambda_max - I。
    """
    adj = np.asarray(adj_mx, dtype=np.float32)
    num_nodes = adj.shape[0]
    # 对称化
    adj_sym = adj + adj.T
    np.fill_diagonal(adj_sym, 0)
    # 度矩阵
    degree = adj_sym.sum(axis=1)
    degree_inv_sqrt = np.where(degree > 0, np.power(degree, -0.5), 0.0)
    D_inv_sqrt = np.diag(degree_inv_sqrt)
    # 归一化拉普拉斯
    L = np.eye(num_nodes, dtype=np.float32) - D_inv_sqrt @ adj_sym @ D_inv_sqrt
    # 估计最大特征值（幂迭代法近似）
    lambda_max = 2.0  # 对于归一化拉普拉斯，lambda_max <= 2
    try:
        eigenvalues = np.linalg.eigvalsh(L)
        lambda_max = float(eigenvalues.max())
        if lambda_max < 1e-6:
            lambda_max = 2.0
    except Exception:
        lambda_max = 2.0
    # 映射到 [-1, 1]
    L_hat = (2.0 * L / lambda_max) - np.eye(num_nodes, dtype=np.float32)
    return L_hat


class ChebyshevConv(nn.Module):
    """Chebyshev 多项式图卷积层。

    使用 K 阶 Chebyshev 多项式近似谱域图卷积：
    T_0 = I, T_1 = L_hat, T_k = 2 * L_hat * T_{k-1} - T_{k-2}
    output = sum_{k=0}^{K-1} T_k * x * theta_k
    """

    def __init__(self, laplacian: torch.Tensor, in_channels: int,
                 out_channels: int, cheb_k: int):
        super().__init__()
        self.cheb_k = cheb_k
        self.register_buffer('laplacian', laplacian)
        self.weight = nn.Parameter(torch.FloatTensor(cheb_k, in_channels, out_channels))
        self.bias = nn.Parameter(torch.FloatTensor(1, 1, out_channels))
        nn.init.xavier_uniform_(self.weight)
        nn.init.zeros_(self.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, T, N, C_in) 或 (B*N, T, C_in)
        Returns:
            (B, T, N, C_out) 或与输入同维度前缀
        """
        original_shape = x.shape
        if x.dim() == 4:
            B, T, N, C = x.shape
            x = x.permute(0, 2, 1, 3).reshape(B * N, T, C)
        else:
            B_times_N, T, C = x.shape
            N = self.laplacian.shape[0]
            B = B_times_N // N

        L = self.laplacian  # (N, N)

        # 计算 Chebyshev 多项式
        cheb_polynomials = [torch.eye(N, device=x.device, dtype=x.dtype)]  # T_0 = I
        if self.cheb_k > 1:
            cheb_polynomials.append(L)  # T_1 = L_hat
        for k in range(2, self.cheb_k):
            cheb_polynomials.append(
                2 * torch.mm(L, cheb_polynomials[-1]) - cheb_polynomials[-2]
            )

        # 图卷积
        # x: (B*N, T, C) -> (B, N, T, C)
        x = x.reshape(B, N, T, C)
        output = torch.zeros(B, N, T, self.weight.shape[2], device=x.device, dtype=x.dtype)
        for k in range(self.cheb_k):
            # T_k * x: (B, N, T, C) -> 用邻接矩阵乘空间维
            tx = torch.einsum('nm,bmtc->bntc', cheb_polynomials[k], x)
            output += torch.einsum('bntc,cd->bntd', tx, self.weight[k])

        output = output + self.bias
        # 恢复原维度格式
        output = output.permute(0, 2, 1, 3)  # (B, T, N, C_out)

        if len(original_shape) == 3:
            output = output.reshape(original_shape[0], original_shape[1], -1)

        return output


class TemporalConv(nn.Module):
    """时间因果卷积 + GLU 门控层。

    使用因果 padding 确保不泄露未来信息，通过 GLU (Gated Linear Unit)
    控制信息流动：output = (conv1d(x) * kernel_size) sigmoid(conv1d(x) * gate)
    """

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3):
        super().__init__()
        self.causal_padding = kernel_size - 1
        # 两路卷积：一路特征提取，一路门控
        self.conv_filter = nn.Conv2d(in_channels, out_channels, (1, kernel_size))
        self.conv_gate = nn.Conv2d(in_channels, out_channels, (1, kernel_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, T, N, C)
        Returns:
            (B, T', N, C_out) 其中 T' = T - kernel_size + 1
        """
        # 因果 padding：在时间维左侧填充
        x = F.pad(x.permute(0, 3, 2, 1), (self.causal_padding, 0))  # (B, C, N, T+pad)
        filter_out = torch.tanh(self.conv_filter(x))
        gate_out = torch.sigmoid(self.conv_gate(x))
        output = filter_out * gate_out  # GLU
        return output.permute(0, 3, 2, 1)  # (B, T', N, C_out)


class STConvBlock(nn.Module):
    """时空卷积块：空间图卷积 -> 时间因果卷积 -> 空间图卷积（三明治结构）"""

    def __init__(self, laplacian: torch.Tensor, in_channels: int,
                 spatial_channels: int, out_channels: int,
                 cheb_k: int, kernel_size: int):
        super().__init__()
        self.spatial_conv1 = ChebyshevConv(laplacian, in_channels, spatial_channels, cheb_k)
        self.temporal_conv = TemporalConv(spatial_channels, out_channels, kernel_size)
        self.spatial_conv2 = ChebyshevConv(laplacian, out_channels, out_channels, cheb_k)
        self.layer_norm = nn.LayerNorm(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, T, N, C)
        Returns:
            (B, T', N, C_out)
        """
        h = self.spatial_conv1(x)
        h = self.temporal_conv(h)
        h = self.spatial_conv2(h)
        h = self.layer_norm(h)
        return h


class STGCN(AbstractTrafficStateModel):
    """STGCN 交通预测模型。

    使用纯卷积架构实现时空交通预测，相比 RNN 系列模型训练速度更快。
    """

    def __init__(self, config, data_feature):
        self.num_nodes = data_feature.get('num_nodes', 1)
        self.feature_dim = data_feature.get('feature_dim', 1)
        config['num_nodes'] = self.num_nodes
        config['feature_dim'] = self.feature_dim

        super().__init__(config, data_feature)

        self.input_window = config.get('input_window', 12)
        self.output_window = config.get('output_window', 12)
        self.output_dim = self.data_feature.get('output_dim', 1)
        self.Ks = config.get('Ks', 3)  # Chebyshev 阶数
        self.Kt = config.get('Kt', 3)  # 时间卷积核大小
        self.blocks = config.get('blocks', [[1, 32, 64], [64, 32, 128]])

        # 计算归一化拉普拉斯矩阵
        adj_mx = self.data_feature.get('adj_mx')
        if adj_mx is None:
            adj_mx = np.eye(self.num_nodes, dtype=np.float32)
        laplacian = _compute_laplacian(adj_mx)
        self.register_buffer('laplacian', torch.FloatTensor(laplacian))

        # 构建 ST-Conv 块
        self.st_blocks = nn.ModuleList()
        temporal_size = self.input_window

        for block_cfg in self.blocks:
            # block_cfg: [in_ch, spatial_ch, out_ch]
            block_in = block_cfg[0]
            spatial_ch = block_cfg[1]
            out_ch = block_cfg[2]
            self.st_blocks.append(
                STConvBlock(self.laplacian, block_in, spatial_ch, out_ch, self.Ks, self.Kt)
            )
            temporal_size = temporal_size - 2 * (self.Kt - 1)  # 两层时间卷积各减 (Kt-1)

        # 最后一个块的输出通道数
        last_out_channels = self.blocks[-1][2] if self.blocks else self.feature_dim

        # 输出层：类似 AGCRN，取最后时间步后用 Conv2d 映射
        # 输入 (B, 1, N, C) -> 输出 (B, T_out, N, output_dim)
        self.end_conv = nn.Conv2d(
            1, self.output_window * self.output_dim,
            kernel_size=(1, last_out_channels), bias=True,
        )

        self.device = config.get('device', torch.device('cpu'))
        self._logger = getLogger()
        self._scaler = self.data_feature.get('scaler')

    def forward(self, batch):
        """
        Args:
            batch: 包含 'X' 的字典，形状 (B, T_in, N, D)
        Returns:
            (B, T_out, N, output_dim)
        """
        x = batch['X']  # (B, T_in, N, D)

        # 逐层 ST-Conv 块
        for block in self.st_blocks:
            x = block(x)

        # x: (B, T', N, C) — T' 可能 < T_in
        # 取最后时间步，通过 Conv2d 映射为多步预测
        output = x[:, -1:, :, :]  # (B, 1, N, C)
        output = self.end_conv(output)  # (B, T_out*output_dim, N, 1)
        output = output.squeeze(-1).reshape(-1, self.output_window, self.output_dim, self.num_nodes)
        output = output.permute(0, 1, 3, 2)  # (B, T_out, N, output_dim)

        return x

    def calculate_loss(self, batch):
        y_true = batch['y']
        y_predicted = self.predict(batch)
        y_true = self._scaler.inverse_transform(y_true[..., :self.output_dim])
        y_predicted = self._scaler.inverse_transform(y_predicted[..., :self.output_dim])
        return loss.masked_mae_torch(y_predicted, y_true, 0)

    def predict(self, batch):
        return self.forward(batch)
