"""
AGCRN（Adaptive Graph Convolutional Recurrent Network）模型实现。

本文件实现了自适应图卷积循环网络，该模型结合了图卷积网络（GCN）和门控循环单元（GRU），
用于交通流量/速度的时空预测任务。

核心创新点：
1. 自适应图卷积（AVWGCN）：通过节点嵌入向量自动生成图的邻接矩阵，
   而非依赖预定义的固定拓扑结构，能捕获数据中隐含的空间关联。
2. Chebyshev 多项式近似：使用切比雪夫多项式对图卷积进行 K 阶近似，
   降低计算复杂度的同时扩大感受野。
3. AGCRNCell：将自适应图卷积融入 GRU 的门控机制中，
   在每个时间步通过图卷积来更新隐状态，实现时空特征的联合建模。

参考论文：Adaptive Graph Convolutional Recurrent Network for Traffic Forecasting (NeurIPS 2020)
"""
import torch
import torch.nn.functional as F
import torch.nn as nn
from logging import getLogger
from libcity.model.abstract_traffic_state_model import AbstractTrafficStateModel
from libcity.model import loss


class AVWGCN(nn.Module):
    """
    自适应图权重图卷积网络（Adaptive Vertex-Wise Graph Convolution Network）。

    通过可学习的节点嵌入向量动态生成图的邻接矩阵，并利用 Chebyshev 多项式
    进行 K 阶图卷积运算。与传统 GCN 不同，该模块不需要预定义的图结构，
    而是从数据中自动学习节点间的空间依赖关系。
    """

    def __init__(self, dim_in, dim_out, cheb_k, embed_dim):
        """
        初始化自适应图卷积模块。

        Args:
            dim_in (int): 输入特征维度。
            dim_out (int): 输出特征维度。
            cheb_k (int): Chebyshev 多项式的阶数，控制图卷积的感受野大小。
            embed_dim (int): 节点嵌入向量的维度。
        """
        super(AVWGCN, self).__init__()
        self.cheb_k = cheb_k
        # 权重参数池：根据节点嵌入动态生成图卷积权重，形状为 (embed_dim, cheb_k, dim_in, dim_out)
        self.weights_pool = nn.Parameter(torch.FloatTensor(embed_dim, cheb_k, dim_in, dim_out))
        # 偏置参数池：根据节点嵌入动态生成偏置，形状为 (embed_dim, dim_out)
        self.bias_pool = nn.Parameter(torch.FloatTensor(embed_dim, dim_out))

    def forward(self, x, node_embeddings):
        """
        前向传播：执行自适应图卷积运算。

        过程：
        1. 通过节点嵌入计算自适应邻接矩阵 A = softmax(ReLU(E * E^T))
        2. 利用 Chebyshev 多项式递推计算 K 阶多项式基：T_0=I, T_1=A, T_k=2*A*T_{k-1}-T_{k-2}
        3. 根据节点嵌入生成对应的卷积权重和偏置
        4. 对输入特征执行 K 阶图卷积并求和

        Args:
            x (torch.Tensor): 输入特征张量，形状为 [B, N, C]，
                其中 B 为批大小，N 为节点数，C 为输入特征维度。
            node_embeddings (torch.Tensor): 节点嵌入向量，形状为 [N, D]，
                其中 D 为嵌入维度。

        Returns:
            torch.Tensor: 图卷积输出特征，形状为 [B, N, dim_out]。
        """
        # x shaped[B, N, C], node_embeddings shaped [N, D] -> supports shaped [N, N]
        # output shape [B, N, C]
        node_num = node_embeddings.shape[0]
        # 自适应邻接矩阵：E * E^T 得到节点间的相似度，经 ReLU 和 Softmax 归一化
        supports = F.softmax(F.relu(torch.mm(node_embeddings, node_embeddings.transpose(0, 1))), dim=1)
        # 构建 Chebyshev 多项式基：T_0 = I（单位矩阵），T_1 = A（邻接矩阵）
        support_set = [torch.eye(node_num).to(supports.device), supports]
        # default cheb_k = 3
        # 递推计算高阶 Chebyshev 多项式：T_k = 2 * A * T_{k-1} - T_{k-2}
        for k in range(2, self.cheb_k):
            support_set.append(torch.matmul(2 * supports, support_set[-1]) - support_set[-2])
        supports = torch.stack(support_set, dim=0)  # (cheb_k, N, N)
        # 根据节点嵌入生成每个节点独有的图卷积权重：(N, cheb_k, dim_in, dim_out)
        weights = torch.einsum('nd,dkio->nkio', node_embeddings, self.weights_pool)
        # 根据节点嵌入生成每个节点独有的偏置：(N, dim_out)
        bias = torch.matmul(node_embeddings, self.bias_pool)
        # 执行 K 阶图卷积：对每个阶次的多项式基分别与输入做矩阵乘法
        x_g = torch.einsum("knm,bmc->bknc", supports, x)  # (B, cheb_k, N, dim_in)
        x_g = x_g.permute(0, 2, 1, 3)  # 调整维度顺序 -> (B, N, cheb_k, dim_in)
        # 聚合各阶次的卷积结果并与权重相乘，加上偏置 -> (B, N, dim_out)
        x_gconv = torch.einsum('bnki,nkio->bno', x_g, weights) + bias
        return x_gconv


class AGCRNCell(nn.Module):
    """
    AGCRN 单元：将自适应图卷积与 GRU 门控机制结合的循环单元。

    与标准 GRU 的区别在于：该单元中的所有线性变换都被替换为自适应图卷积（AVWGCN），
    使得每个时间步的信息传递都考虑了空间拓扑结构，实现了时空特征的联合建模。

    GRU 的门控机制包括：
    - 更新门（z）：控制保留多少旧状态
    - 重置门（r）：控制候选状态中包含多少旧状态信息
    - 候选状态（hc）：由当前输入和重置后的旧状态生成
    - 最终状态（h）：由更新门在旧状态和候选状态之间插值
    """

    def __init__(self, node_num, dim_in, dim_out, cheb_k, embed_dim):
        """
        初始化 AGCRN 循环单元。

        Args:
            node_num (int): 图中节点的数量。
            dim_in (int): 输入特征维度。
            dim_out (int): 隐藏状态维度（输出维度）。
            cheb_k (int): Chebyshev 多项式的阶数。
            embed_dim (int): 节点嵌入向量的维度。
        """
        super(AGCRNCell, self).__init__()
        self.node_num = node_num
        self.hidden_dim = dim_out
        # 门控图卷积：输入为 (输入特征 + 隐藏状态) 的拼接，输出为 2*hidden_dim（更新门+重置门）
        self.gate = AVWGCN(dim_in+self.hidden_dim, 2*dim_out, cheb_k, embed_dim)
        # 候选状态图卷积：输入为 (输入特征 + 重置后隐藏状态) 的拼接，输出为 hidden_dim
        self.update = AVWGCN(dim_in+self.hidden_dim, dim_out, cheb_k, embed_dim)

    def forward(self, x, state, node_embeddings):
        """
        前向传播：执行一个时间步的 AGCRN 单元计算。

        实现了图卷积增强的 GRU 逻辑：
        1. 将当前输入 x 与上一时刻隐藏状态拼接
        2. 通过门控图卷积计算更新门 z 和重置门 r
        3. 使用重置门控制旧状态的参与程度，生成候选状态
        4. 通过更新门在旧状态和候选状态之间插值，得到新的隐藏状态

        Args:
            x (torch.Tensor): 当前时间步的输入，形状为 [B, N, input_dim]。
            state (torch.Tensor): 上一时间步的隐藏状态，形状为 [B, N, hidden_dim]。
            node_embeddings (torch.Tensor): 节点嵌入向量，形状为 [N, embed_dim]。

        Returns:
            torch.Tensor: 更新后的隐藏状态，形状为 [B, N, hidden_dim]。
        """
        # x: B, num_nodes, input_dim
        # state: B, num_nodes, hidden_dim
        state = state.to(x.device)
        # 拼接输入特征和上一时刻的隐藏状态
        input_and_state = torch.cat((x, state), dim=-1)
        # 通过门控图卷积计算更新门 z 和重置门 r，并用 sigmoid 激活到 (0, 1) 范围
        z_r = torch.sigmoid(self.gate(input_and_state, node_embeddings))
        z, r = torch.split(z_r, self.hidden_dim, dim=-1)  # 分离更新门 z 和重置门 r
        # 候选状态：将输入与"重置后的旧状态"拼接（重置门 r 控制旧状态的保留程度）
        candidate = torch.cat((x, z*state), dim=-1)
        # 通过候选状态图卷积并用 tanh 激活，得到候选隐状态
        hc = torch.tanh(self.update(candidate, node_embeddings))
        # 最终隐藏状态：更新门 z 在旧状态 state 和候选状态 hc 之间线性插值
        # 注意：这里使用 z 作为旧状态的权重，(1-z) 作为候选状态的权重
        h = r*state + (1-r)*hc
        return h

    def init_hidden_state(self, batch_size):
        """
        初始化隐藏状态为全零张量。

        Args:
            batch_size (int): 批大小。

        Returns:
            torch.Tensor: 全零的初始隐藏状态，形状为 [batch_size, node_num, hidden_dim]。
        """
        return torch.zeros(batch_size, self.node_num, self.hidden_dim)


class AVWDCRNN(nn.Module):
    """
    自适应图权重扩散卷积循环神经网络（Adaptive Vertex-Wise Diffusion Convolutional RNN）。

    由多层 AGCRNCell 堆叠而成的编码器，用于处理时空序列数据。
    每一层在时间维度上展开循环计算，并将输出传递给下一层作为输入。
    最终输出每个时间步的隐藏状态以及每层最后时刻的隐藏状态。
    """

    def __init__(self, config):
        """
        初始化 AVWDCRNN 编码器。

        Args:
            config (dict): 配置参数字典，包含以下关键参数：
                - num_nodes (int): 图中节点数量。
                - feature_dim (int): 输入特征维度。
                - rnn_units (int): RNN 隐藏层维度，默认 64。
                - embed_dim (int): 节点嵌入维度，默认 10。
                - num_layers (int): DCRNN 层数，默认 2。
                - cheb_order (int): Chebyshev 多项式阶数，默认 2。
        """
        super(AVWDCRNN, self).__init__()
        self.num_nodes = config['num_nodes']
        self.feature_dim = config['feature_dim']
        self.hidden_dim = config.get('rnn_units', 64)
        self.embed_dim = config.get('embed_dim', 10)
        self.num_layers = config.get('num_layers', 2)
        self.cheb_k = config.get('cheb_order', 2)
        assert self.num_layers >= 1, 'At least one DCRNN layer in the Encoder.'

        # 构建多层 AGCRNCell，第一层输入维度为特征维度，后续层输入维度为隐藏维度
        self.dcrnn_cells = nn.ModuleList()
        self.dcrnn_cells.append(AGCRNCell(self.num_nodes, self.feature_dim,
                                          self.hidden_dim, self.cheb_k, self.embed_dim))
        for _ in range(1, self.num_layers):
            self.dcrnn_cells.append(AGCRNCell(self.num_nodes, self.hidden_dim,
                                              self.hidden_dim, self.cheb_k, self.embed_dim))

    def forward(self, x, init_state, node_embeddings):
        """
        前向传播：按层逐时间步执行循环计算。

        处理流程：
        1. 对每一层，依次处理输入序列的每个时间步
        2. 当前层的输出作为下一层的输入
        3. 记录每层最后时刻的隐藏状态

        Args:
            x (torch.Tensor): 输入序列，形状为 (B, T, N, D)，
                其中 B 为批大小，T 为时间步数，N 为节点数，D 为特征维度。
            init_state (list): 各层的初始隐藏状态，形状为 (num_layers, B, N, hidden_dim)。
            node_embeddings (torch.Tensor): 节点嵌入向量，形状为 [N, embed_dim]。

        Returns:
            tuple:
                - current_inputs (torch.Tensor): 最后一层所有时间步的输出，形状为 (B, T, N, hidden_dim)。
                - output_hidden (list): 各层最后时刻的隐藏状态列表。
        """
        # shape of x: (B, T, N, D)
        # shape of init_state: (num_layers, B, N, hidden_dim)
        assert x.shape[2] == self.num_nodes and x.shape[3] == self.feature_dim
        seq_length = x.shape[1]
        current_inputs = x
        output_hidden = []
        for i in range(self.num_layers):  # 逐层处理
            state = init_state[i]
            inner_states = []
            for t in range(seq_length):  # 逐时间步处理
                state = self.dcrnn_cells[i](current_inputs[:, t, :, :], state, node_embeddings)
                inner_states.append(state)
            output_hidden.append(state)  # 记录该层最后时刻的隐藏状态
            current_inputs = torch.stack(inner_states, dim=1)  # 该层的输出作为下一层的输入
        # current_inputs: the outputs of last layer: (B, T, N, hidden_dim)
        # output_hidden: the last state for each layer: (num_layers, B, N, hidden_dim)
        # last_state: (B, N, hidden_dim)
        return current_inputs, output_hidden

    def init_hidden(self, batch_size):
        """
        初始化所有层的隐藏状态。

        Args:
            batch_size (int): 批大小。

        Returns:
            torch.Tensor: 所有层的初始隐藏状态堆叠而成的张量，
                形状为 (num_layers, batch_size, N, hidden_dim)。
        """
        init_states = []
        for i in range(self.num_layers):
            init_states.append(self.dcrnn_cells[i].init_hidden_state(batch_size))
        return torch.stack(init_states, dim=0)      # (num_layers, B, N, hidden_dim)


class AGCRN(AbstractTrafficStateModel):
    """
    AGCRN（自适应图卷积循环网络）交通预测模型。

    该模型的主要架构：
    1. 可学习的节点嵌入层：自动捕获节点间的空间关联
    2. AVWDCRNN 编码器：多层自适应图卷积 GRU，提取时空特征
    3. CNN 预测头：将编码器输出映射为多步预测结果

    模型特点：
    - 不依赖预定义的图拓扑结构，通过端到端学习自动发现空间模式
    - 将图卷积与循环神经网络深度融合，实现时空联合建模
    - 支持多步预测
    """

    def __init__(self, config, data_feature):
        """
        初始化 AGCRN 模型。

        Args:
            config (dict): 模型配置参数，包含以下关键参数：
                - input_window (int): 输入时间窗口长度。
                - output_window (int): 输出（预测）时间窗口长度。
                - rnn_units (int): RNN 隐藏层维度，默认 64。
                - embed_dim (int): 节点嵌入维度，默认 10。
                - device: 计算设备（CPU 或 GPU）。
            data_feature (dict): 数据集特征信息，包含：
                - num_nodes (int): 节点数量。
                - feature_dim (int): 特征维度。
                - output_dim (int): 输出维度。
                - scaler: 数据归一化/反归一化工具。
        """
        self.num_nodes = data_feature.get('num_nodes', 1)
        self.feature_dim = data_feature.get('feature_dim', 1)
        config['num_nodes'] = self.num_nodes
        config['feature_dim'] = self.feature_dim

        super().__init__(config, data_feature)
        self.input_window = config.get('input_window', 1)
        self.output_window = config.get('output_window', 1)
        self.output_dim = self.data_feature.get('output_dim', 1)
        self.hidden_dim = config.get('rnn_units', 64)
        self.embed_dim = config.get('embed_dim', 10)

        # 可学习的节点嵌入参数，用于自适应生成图结构
        self.node_embeddings = nn.Parameter(torch.randn(self.num_nodes, self.embed_dim), requires_grad=True)
        # AVWDCRNN 编码器：多层自适应图卷积 GRU
        self.encoder = AVWDCRNN(config)
        # CNN 预测头：将最后时刻的隐藏状态映射为多步多维预测结果
        # 输入通道为 1，输出通道为 output_window * output_dim
        self.end_conv = nn.Conv2d(1, self.output_window * self.output_dim, kernel_size=(1, self.hidden_dim), bias=True)

        self.device = config.get('device', torch.device('cpu'))
        self._logger = getLogger()
        self._scaler = self.data_feature.get('scaler')  # 数据归一化器，用于反归一化
        self._init_parameters()

    def _init_parameters(self):
        """
        初始化模型参数。

        使用 Xavier 均匀分布初始化权重矩阵（维度 > 1 的参数），
        使用均匀分布初始化偏置向量（维度 <= 1 的参数），
        以保证前向传播时各层的方差保持一致。
        """
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)  # 权重矩阵使用 Xavier 初始化
            else:
                nn.init.uniform_(p)  # 偏置使用均匀分布初始化

    def forward(self, batch):
        """
        前向传播：从输入序列生成预测结果。

        流程：
        1. 初始化编码器的隐藏状态
        2. 通过 AVWDCRNN 编码器提取时空特征
        3. 取最后一个时间步的输出
        4. 通过 CNN 预测头生成多步预测

        Args:
            batch (dict): 输入数据字典，包含：
                - 'X' (torch.Tensor): 输入特征序列，形状为 (B, T_in, N, D)。

        Returns:
            torch.Tensor: 预测结果，形状为 (B, T_out, N, output_dim)。
        """
        # source: B, T_1, N, D
        # target: B, T_2, N, D
        # supports = F.softmax(F.relu(torch.mm(self.nodevec1, self.nodevec1.transpose(0,1))), dim=1)
        source = batch['X']

        # 初始化所有层的隐藏状态
        init_state = self.encoder.init_hidden(source.shape[0])
        # 编码器前向传播，提取时空特征
        output, _ = self.encoder(source, init_state, self.node_embeddings)  # B, T, N, hidden
        # 取最后一个时间步的输出作为编码结果
        output = output[:, -1:, :, :]                                       # B, 1, N, hidden

        # CNN 预测头：将编码结果映射为多步预测
        output = self.end_conv(output)                           # B, T*C, N, 1
        output = output.squeeze(-1).reshape(-1, self.output_window, self.output_dim, self.num_nodes)
        output = output.permute(0, 1, 3, 2)                      # B, T, N, C
        return output

    def calculate_loss(self, batch):
        """
        计算训练损失。

        使用掩码 MAE 作为损失函数，忽略零值位置的误差。
        在计算损失前先对预测值和真实值进行反归一化，以获得原始尺度上的误差。

        Args:
            batch (dict): 输入数据字典，包含 'X'（输入）和 'y'（标签）。

        Returns:
            torch.Tensor: 掩码 MAE 损失值。
        """
        y_true = batch['y']
        y_predicted = self.predict(batch)
        # 反归一化：将归一化后的值还原到原始尺度
        y_true = self._scaler.inverse_transform(y_true[..., :self.output_dim])
        y_predicted = self._scaler.inverse_transform(y_predicted[..., :self.output_dim])
        # 使用掩码 MAE 损失，忽略真实值为 0 的位置
        return loss.masked_mae_torch(y_predicted, y_true, 0)

    def predict(self, batch):
        """
        对输入批次进行预测。

        Args:
            batch (dict): 输入数据字典。

        Returns:
            torch.Tensor: 预测结果。
        """
        return self.forward(batch)
