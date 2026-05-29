"""
Graph WaveNet 模型实现。

结合自适应邻接矩阵（可学习节点嵌入）和预定义邻接矩阵，
使用扩张因果卷积在时间维度上指数级扩大感受野，实现高效的时空预测。

核心组件：
1. AdaptiveAdj: 通过可学习节点嵌入生成自适应邻接矩阵
2. DilatedCausalConv1D: 时间维扩张因果卷积
3. GatedTemporalConv: 门控时间卷积（sigmoid + tanh 双分支）
4. GraphWaveNetBlock: 图卷积 + 门控时间卷积的组合块

参考论文：Graph WaveNet for Deep Spatial-Temporal Graph Modeling (IJCAI 2019)
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from logging import getLogger

from libcity.model.abstract_traffic_state_model import AbstractTrafficStateModel
from libcity.model import loss


class AdaptiveAdj(nn.Module):
    """自适应邻接矩阵生成模块。

    通过两组可学习的节点嵌入 E1, E2 生成自适应邻接矩阵：
    A_adp = softmax(ReLU(E1 * E2^T))
    """

    def __init__(self, num_nodes: int, embed_dim: int):
        super().__init__()
        self.node_embedding1 = nn.Parameter(torch.randn(num_nodes, embed_dim))
        self.node_embedding2 = nn.Parameter(torch.randn(embed_dim, num_nodes))
        nn.init.xavier_uniform_(self.node_embedding1)
        nn.init.xavier_uniform_(self.node_embedding2)

    def forward(self) -> torch.Tensor:
        """返回自适应邻接矩阵 (N, N)"""
        return F.softmax(F.relu(torch.mm(self.node_embedding1, self.node_embedding2)), dim=1)


class GraphConv(nn.Module):
    """图卷积层，支持预定义和自适应邻接矩阵。"""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.weight = nn.Parameter(torch.FloatTensor(in_channels, out_channels))
        self.bias = nn.Parameter(torch.FloatTensor(out_channels))
        nn.init.xavier_uniform_(self.weight)
        nn.init.zeros_(self.bias)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, N, C_in)
            adj: (N, N) — 邻接矩阵（可以是预定义的或自适应的）
        Returns:
            (B, N, C_out)
        """
        support = torch.mm(x.reshape(-1, x.shape[-1]), self.weight)
        support = support.reshape(x.shape[0], x.shape[1], -1)
        output = torch.einsum('nm,bmc->bnc', adj, support)
        return output + self.bias


class GatedTemporalConv(nn.Module):
    """门控时间卷积：使用扩张因果卷积和 sigmoid/tanh 双分支门控。

    output = sigmoid(Conv1d(x)) * tanh(Conv1d(x))
    """

    def __init__(self, in_channels: int, out_channels: int,
                 kernel_size: int = 2, dilation: int = 1):
        super().__init__()
        self.causal_padding = (kernel_size - 1) * dilation
        self.conv_filter = nn.Conv1d(
            in_channels, out_channels, kernel_size,
            dilation=dilation, padding=0
        )
        self.conv_gate = nn.Conv1d(
            in_channels, out_channels, kernel_size,
            dilation=dilation, padding=0
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, N, T, C) — 注意时间在第三维
        Returns:
            (B, N, T, C_out) — 时间维度不变（因果 padding）
        """
        B, N, T, C = x.shape
        # 重塑为 (B*N, C, T) 以适配 Conv1d
        x_flat = x.reshape(B * N, C, T)
        # 因果 padding
        x_flat = F.pad(x_flat, (self.causal_padding, 0))
        filter_out = torch.tanh(self.conv_filter(x_flat))
        gate_out = torch.sigmoid(self.conv_gate(x_flat))
        output = filter_out * gate_out
        # 重塑回 (B, N, T, C_out)
        C_out = output.shape[1]
        return output.reshape(B, N, C_out, T).permute(0, 1, 3, 2)


class GraphWaveNetBlock(nn.Module):
    """Graph WaveNet 基本块：图卷积 + 门控时间卷积 + 残差连接。

    时间卷积使用扩张因果卷积，每个块的扩张率翻倍以指数级扩大感受野。
    """

    def __init__(self, in_channels: int, residual_channels: int,
                 skip_channels: int, dilation: int,
                 kernel_size: int, num_nodes: int,
                 use_gcn: bool, addaptadj: bool, aptinit_adj: torch.Tensor = None):
        super().__init__()
        self.use_gcn = use_gcn
        self.addaptadj = addaptadj

        # 门控时间卷积
        self.temporal_conv = GatedTemporalConv(
            in_channels, 2 * residual_channels, kernel_size, dilation
        )

        # 图卷积（预定义邻接矩阵）
        if use_gcn:
            self.gcn_predefined = GraphConv(residual_channels, residual_channels)
            if addaptadj:
                self.gcn_adaptive = GraphConv(residual_channels, residual_channels)
                if aptinit_adj is not None:
                    self.register_buffer('aptinit_adj', aptinit_adj)

        # 残差投影和跳跃连接投影
        self.residual_conv = nn.Conv2d(residual_channels, residual_channels, (1, 1))
        self.skip_conv = nn.Conv2d(residual_channels, skip_channels, (1, 1))

    def forward(self, x: torch.Tensor, skip_aggregate: torch.Tensor,
                adj_predefined: torch.Tensor,
                adj_adaptive: torch.Tensor = None) -> tuple:
        """
        Args:
            x: (B, T, N, C_in)
            skip_aggregate: 累积的跳跃连接特征
            adj_predefined: 预定义邻接矩阵 (N, N)
            adj_adaptive: 自适应邻接矩阵 (N, N)，可选
        Returns:
            (x_new, skip_new): 更新后的特征和跳跃连接
        """
        # 门控时间卷积 (GatedTemporalConv 内部已应用 tanh*sigmoid 门控)
        h = self.temporal_conv(x)  # (B, T, N, 2*residual_channels)
        B, T, N, C = h.shape

        # 图卷积（只处理前半部分通道）
        h_gcn = None
        if self.use_gcn:
            h_residual = h[..., :C // 2]  # (B, T, N, residual_channels)
            h_spatial = h_residual.reshape(B * T, N, C // 2)
            h_gcn = self.gcn_predefined(h_spatial, adj_predefined)
            if self.addaptadj and adj_adaptive is not None:
                h_gcn = h_gcn + self.gcn_adaptive(h_spatial, adj_adaptive)
            h_gcn = h_gcn.reshape(B, T, N, C // 2)

        # 跳跃连接（使用后半部分通道 + GCN 输出）
        h_for_skip = h_gcn if h_gcn is not None else h[..., :C // 2]
        skip_out = self.skip_conv(h_for_skip.permute(0, 3, 2, 1)).permute(0, 3, 2, 1)
        skip_aggregate = skip_aggregate + skip_out

        # 残差连接
        residual_out = self.residual_conv(h_for_skip.permute(0, 3, 2, 1)).permute(0, 3, 2, 1)
        x_new = residual_out + x

        return x_new, skip_aggregate


class GWNet(AbstractTrafficStateModel):
    """Graph WaveNet 交通预测模型。

    结合自适应邻接矩阵和预定义邻接矩阵，使用扩张因果卷积
    实现高效时空特征建模。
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
        self.residual_channels = config.get('residual_channels', 32)
        self.skip_channels = config.get('skip_channels', 64)
        self.end_channels = config.get('end_channels', 128)
        self.num_blocks = config.get('blocks', 4)
        self.num_layers = config.get('layers', 2)
        self.kernel_size = config.get('kernel_size', 2)
        self.use_gcn = config.get('gcn_bool', True)
        self.addaptadj = config.get('addaptadj', True)
        self.aptinit = config.get('aptinit', True)
        self.dropout = config.get('dropout', 0.3)
        self.embed_dim = config.get('embed_dim', 10)

        # 预定义邻接矩阵
        adj_mx = self.data_feature.get('adj_mx')
        if adj_mx is None:
            adj_mx = np.eye(self.num_nodes, dtype=np.float32)

        # 构建预定义邻接矩阵的扩散支持（正向 + 反向）
        adj_tensor = self._normalize_adj(adj_mx)
        self.register_buffer('adj_predefined', torch.FloatTensor(adj_tensor))

        # 自适应邻接矩阵
        if self.addaptadj:
            self.adaptive_adj = AdaptiveAdj(self.num_nodes, self.embed_dim)

        # 输入投影
        self.input_conv = nn.Conv2d(self.feature_dim, self.residual_channels, (1, 1))

        # 构建 WaveNet 块
        total_depth = self.num_blocks * self.num_layers
        self.blocks = nn.ModuleList()
        for block_idx in range(self.num_blocks):
            for layer_idx in range(self.num_layers):
                depth = block_idx * self.num_layers + layer_idx
                dilation = 2 ** depth
                in_ch = self.residual_channels if depth == 0 else self.residual_channels
                self.blocks.append(
                    GraphWaveNetBlock(
                        in_ch, self.residual_channels, self.skip_channels,
                        dilation, self.kernel_size, self.num_nodes,
                        self.use_gcn, self.addaptadj,
                        aptinit_adj=self.adj_predefined if self.aptinit else None,
                    )
                )

        # 输出层
        self.end_conv1 = nn.Conv2d(self.skip_channels, self.end_channels, (1, 1))
        self.end_conv2 = nn.Conv2d(self.end_channels, self.output_window * self.output_dim, (1, 1))

        self.device = config.get('device', torch.device('cpu'))
        self._logger = getLogger()
        self._scaler = self.data_feature.get('scaler')

        self._init_parameters()

    def _normalize_adj(self, adj: np.ndarray) -> np.ndarray:
        """行归一化邻接矩阵"""
        adj = np.asarray(adj, dtype=np.float32)
        row_sum = adj.sum(axis=1, keepdims=True)
        row_sum = np.where(row_sum == 0, 1.0, row_sum)
        return adj / row_sum

    def _init_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
            else:
                nn.init.uniform_(p)

    def forward(self, batch):
        """
        Args:
            batch: 包含 'X' 的字典，形状 (B, T_in, N, D)
        Returns:
            (B, T_out, N, output_dim)
        """
        x = batch['X']  # (B, T_in, N, D)
        B, T, N, D = x.shape

        # 输入投影
        x = x.permute(0, 3, 2, 1)  # (B, D, N, T)
        x = self.input_conv(x)  # (B, residual_channels, N, T)
        x = x.permute(0, 3, 2, 1)  # (B, T, N, residual_channels)

        # 获取自适应邻接矩阵
        adj_adaptive = None
        if self.addaptadj:
            adj_adaptive = self.adaptive_adj()

        # 逐块处理，累积跳跃连接
        skip_aggregate = torch.zeros(B, T, N, self.skip_channels, device=x.device)
        for block in self.blocks:
            x, skip_aggregate = block(x, skip_aggregate, self.adj_predefined, adj_adaptive)

        # 输出层
        skip = skip_aggregate[:, -1:, :, :]  # 取最后一个时间步
        skip = skip.permute(0, 3, 2, 1)  # (B, skip_channels, N, 1)
        h = F.relu(self.end_conv1(skip))
        h = self.dropout * F.dropout(h, training=self.training)
        h = self.end_conv2(h)  # (B, T_out*output_dim, N, 1)
        h = h.squeeze(-1).reshape(B, self.output_window, self.output_dim, N)
        h = h.permute(0, 1, 3, 2)  # (B, T_out, N, output_dim)

        return h

    def calculate_loss(self, batch):
        y_true = batch['y']
        y_predicted = self.predict(batch)
        y_true = self._scaler.inverse_transform(y_true[..., :self.output_dim])
        y_predicted = self._scaler.inverse_transform(y_predicted[..., :self.output_dim])
        return loss.masked_mae_torch(y_predicted, y_true, 0)

    def predict(self, batch):
        return self.forward(batch)
