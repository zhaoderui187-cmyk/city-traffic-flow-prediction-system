"""
DCRNN（Diffusion Convolutional Recurrent Neural Network）模型实现。

扩散卷积循环网络，通过双向扩散过程捕获交通网络中的空间依赖关系，
并结合 GRU 门控机制建模时间动态特性。

核心组件：
1. DiffusionConv：基于随机游走矩阵的双向扩散图卷积
2. DCRNNCell：将扩散卷积嵌入 GRU 的循环单元
3. DCRNNEncoder / DCRNNDecoder：编解码器结构，支持 scheduled sampling

参考论文：Diffusion Convolutional Recurrent Neural Network: Data-Driven Traffic Forecasting (ICLR 2018)
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from logging import getLogger
from scipy import sparse as sp

from libcity.model.abstract_traffic_state_model import AbstractTrafficStateModel
from libcity.model import loss


def _build_diffusion_matrix(adj_mx: np.ndarray, diffusion_steps: int) -> list:
    """构造双向扩散矩阵列表。

    从邻接矩阵出发，计算出度归一化和入度归一化的转移矩阵，
    分别作为正向和反向扩散过程的一步转移概率。

    Args:
        adj_mx: 邻接矩阵，形状 (N, N)
        diffusion_steps: 扩散步数

    Returns:
        扩散矩阵列表，长度为 2 * diffusion_steps
    """
    adj = np.asarray(adj_mx, dtype=np.float32)
    num_nodes = adj.shape[0]

    # 出度归一化（行归一化）：D_o^{-1} A
    row_sum = adj.sum(axis=1, keepdims=True)
    row_sum = np.where(row_sum == 0, 1.0, row_sum)
    trans_out = adj / row_sum

    # 入度归一化（列归一化）：D_i^{-1} A^T
    col_sum = adj.sum(axis=0, keepdims=True)
    col_sum = np.where(col_sum == 0, 1.0, col_sum)
    trans_in = adj.T / col_sum

    matrices = []
    for k in range(diffusion_steps):
        # 正向扩散 k 步
        if k == 0:
            matrices.append(np.eye(num_nodes, dtype=np.float32))
        else:
            matrices.append(np.linalg.matrix_power(trans_out, k))
    for k in range(diffusion_steps):
        # 反向扩散 k 步
        if k == 0:
            matrices.append(np.eye(num_nodes, dtype=np.float32))
        else:
            matrices.append(np.linalg.matrix_power(trans_in, k))

    return matrices


class DiffusionConv(nn.Module):
    """扩散图卷积层。

    对输入特征执行双向多步扩散卷积，将扩散矩阵作为固定的图结构信息，
    对每个扩散步骤使用独立的权重矩阵。
    """

    def __init__(self, supports: torch.Tensor, input_dim: int, output_dim: int):
        """
        Args:
            supports: 扩散矩阵，形状 (num_matrices, N, N)
            input_dim: 输入特征维度
            output_dim: 输出特征维度
        """
        super().__init__()
        self.num_matrices = supports.shape[0]
        self.register_buffer('supports', supports)
        self.weights = nn.Parameter(torch.FloatTensor(self.num_matrices, input_dim, output_dim))
        self.bias = nn.Parameter(torch.FloatTensor(output_dim))
        nn.init.xavier_uniform_(self.weights)
        nn.init.uniform_(self.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: 输入特征 (B, N, input_dim)
        Returns:
            输出特征 (B, N, output_dim)
        """
        # 对每个扩散矩阵分别做图卷积后求和
        # supports: (K, N, N), x: (B, N, D_in), weights: (K, D_in, D_out)
        supports_times_x = torch.einsum('knm,bmc->bknc', self.supports, x)  # (B, K, N, D_in)
        output = torch.einsum('bknc,kcd->bnd', supports_times_x, self.weights)  # (B, N, D_out)
        return output + self.bias


class DCRNNCell(nn.Module):
    """DCRNN 循环单元：将扩散卷积嵌入 GRU 门控机制。

    与标准 GRU 的区别：所有线性变换替换为 DiffusionConv。
    """

    def __init__(self, num_nodes: int, input_dim: int, hidden_dim: int,
                 supports: torch.Tensor):
        super().__init__()
        self.num_nodes = num_nodes
        self.hidden_dim = hidden_dim

        # 门控扩散卷积：[x, h] -> [z, r] (2 * hidden_dim)
        self.gate_conv = DiffusionConv(supports, input_dim + hidden_dim, 2 * hidden_dim)
        # 候选状态扩散卷积：[x, r*h] -> hc (hidden_dim)
        self.candidate_conv = DiffusionConv(supports, input_dim + hidden_dim, hidden_dim)

    def forward(self, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: 当前时间步输入 (B, N, input_dim)
            h: 上一时间步隐藏状态 (B, N, hidden_dim)
        Returns:
            新的隐藏状态 (B, N, hidden_dim)
        """
        combined = torch.cat([x, h], dim=-1)
        gates = torch.sigmoid(self.gate_conv(combined))
        z, r = torch.split(gates, self.hidden_dim, dim=-1)

        candidate_input = torch.cat([x, r * h], dim=-1)
        hc = torch.tanh(self.candidate_conv(candidate_input))

        new_h = z * h + (1 - z) * hc
        return new_h

    def init_hidden(self, batch_size: int) -> torch.Tensor:
        return torch.zeros(batch_size, self.num_nodes, self.hidden_dim)


class DCRNNEncoder(nn.Module):
    """多层 DCRNNCell 编码器，逐时间步处理输入序列。"""

    def __init__(self, num_nodes: int, input_dim: int, hidden_dim: int,
                 num_layers: int, supports: torch.Tensor):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.cells = nn.ModuleList()
        self.cells.append(DCRNNCell(num_nodes, input_dim, hidden_dim, supports))
        for _ in range(1, num_layers):
            self.cells.append(DCRNNCell(num_nodes, hidden_dim, hidden_dim, supports))

    def forward(self, x: torch.Tensor, init_states: list) -> tuple:
        """
        Args:
            x: 输入序列 (B, T, N, D)
            init_states: 各层初始隐藏状态列表
        Returns:
            last_states: 各层最后时刻的隐藏状态列表
        """
        seq_len = x.shape[1]
        current_input = x
        last_states = []

        for layer_idx in range(self.num_layers):
            state = init_states[layer_idx]
            for t in range(seq_len):
                state = self.cells[layer_idx](current_input[:, t], state)
            last_states.append(state)
            current_input = state.unsqueeze(1).expand(-1, seq_len, -1, -1)

        return last_states


class DCRNNDecoder(nn.Module):
    """多层 DCRNNCell 解码器，逐步生成预测序列。"""

    def __init__(self, num_nodes: int, output_dim: int, hidden_dim: int,
                 num_layers: int, supports: torch.Tensor):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.cells = nn.ModuleList()
        # 解码器第一层输入维度为 output_dim（使用上一步的预测值）
        self.cells.append(DCRNNCell(num_nodes, output_dim, hidden_dim, supports))
        for _ in range(1, num_layers):
            self.cells.append(DCRNNCell(num_nodes, hidden_dim, hidden_dim, supports))
        # 输出投影层：将隐藏状态映射为预测值
        self.projection = nn.Linear(hidden_dim, output_dim)

    def forward(self, init_states: list, output_window: int,
                teacher_input: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            init_states: 编码器各层的最后隐藏状态
            output_window: 预测步长
            teacher_input: 可选的 teacher forcing 输入 (B, T_out, N, output_dim)
        Returns:
            预测序列 (B, T_out, N, output_dim)
        """
        states = list(init_states)
        batch_size = states[0].shape[0]
        num_nodes = states[0].shape[1]

        # 第一步使用零输入
        current_input = torch.zeros(batch_size, num_nodes,
                                    self.projection.out_features,
                                    device=states[0].device)
        predictions = []

        for t in range(output_window):
            for layer_idx in range(self.num_layers):
                states[layer_idx] = self.cells[layer_idx](current_input, states[layer_idx])
                current_input = states[layer_idx]

            pred = self.projection(current_input)  # (B, N, output_dim)
            predictions.append(pred)

            if teacher_input is not None and t < teacher_input.shape[1]:
                # Scheduled sampling: 以一定概率使用真实值
                current_input = teacher_input[:, t]
            else:
                current_input = pred

        return torch.stack(predictions, dim=1)  # (B, T_out, N, output_dim)


class DCRNN(AbstractTrafficStateModel):
    """DCRNN 交通预测模型。

    使用预定义的邻接矩阵构造双向扩散矩阵，通过编解码器架构
    实现多步交通状态预测。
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
        self.hidden_dim = config.get('rnn_units', 64)
        self.num_layers = config.get('num_layers', 2)
        self.diffusion_steps = config.get('diffusion_steps', 2)

        # 从数据特征获取预定义邻接矩阵，构造扩散矩阵
        adj_mx = self.data_feature.get('adj_mx')
        if adj_mx is None:
            adj_mx = np.eye(self.num_nodes, dtype=np.float32)
        diff_matrices = _build_diffusion_matrix(adj_mx, self.diffusion_steps)
        supports = torch.FloatTensor(np.array(diff_matrices))
        self.register_buffer('supports', supports)

        # 编码器和解码器
        self.encoder = DCRNNEncoder(
            self.num_nodes, self.feature_dim, self.hidden_dim,
            self.num_layers, self.supports
        )
        self.decoder = DCRNNDecoder(
            self.num_nodes, self.output_dim, self.hidden_dim,
            self.num_layers, self.supports
        )

        self.device = config.get('device', torch.device('cpu'))
        self._logger = getLogger()
        self._scaler = self.data_feature.get('scaler')

        self._init_parameters()

    def _init_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
            else:
                nn.init.uniform_(p)

    def forward(self, batch):
        source = batch['X']  # (B, T_in, N, D)

        # 初始化隐藏状态
        init_states = [cell.init_hidden(source.shape[0]).to(source.device)
                       for cell in self.encoder.cells]

        # 编码
        encoder_states = self.encoder(source, init_states)

        # 解码（推理模式：无 teacher forcing）
        output = self.decoder(encoder_states, self.output_window)  # (B, T_out, N, output_dim)
        return output

    def calculate_loss(self, batch):
        y_true = batch['y']
        y_predicted = self.predict(batch)
        y_true = self._scaler.inverse_transform(y_true[..., :self.output_dim])
        y_predicted = self._scaler.inverse_transform(y_predicted[..., :self.output_dim])
        return loss.masked_mae_torch(y_predicted, y_true, 0)

    def predict(self, batch):
        return self.forward(batch)
