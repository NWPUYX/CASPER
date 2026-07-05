"""Graph Constructor: 将 slot features 转化为结构化场景图谱"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class EdgePredictor(nn.Module):
    """边存在性预测: 节点特征 → 邻接矩阵"""
    def __init__(self, d_node: int = 64):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(d_node * 2, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )
    
    def forward(self, V: torch.Tensor) -> torch.Tensor:
        """
        Args:
            V: [B, K, d_node] 节点特征
        Returns:
            logits: [B, K, K] 边存在的 logits
        """
        B, K, _ = V.shape
        V_i = V.unsqueeze(2).expand(-1, -1, K, -1)   # [B, K, K, d]
        V_j = V.unsqueeze(1).expand(-1, K, -1, -1)   # [B, K, K, d]
        V_pair = torch.cat([V_i, V_j], dim=-1)        # [B, K, K, 2*d]
        logits = self.fc(V_pair).squeeze(-1)          # [B, K, K]
        return logits


class TypePredictor(nn.Module):
    """边类型预测: 节点对特征 → M 类边类型概率"""
    def __init__(self, d_node: int = 64, num_types: int = 4):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(d_node * 2, 64),
            nn.ReLU(),
            nn.Linear(64, num_types),
        )
    
    def forward(self, edges: torch.Tensor) -> torch.Tensor:
        """
        Args:
            edges: [B, E, d_node*2] 有效边的节点对特征
        Returns:
            type_logits: [B, E, num_types]
        """
        return self.fc(edges)


def extract_effective_edges(
    V: torch.Tensor,
    E_adj: torch.Tensor,
    k_neighbors: int = 3
) -> tuple:
    """从邻接矩阵中提取 top-k 有效边的节点对特征
    
    Args:
        V:     [B, K, d_node] 节点特征
        E_adj: [B, K, K] 邻接权值 (sigmoid 后)
        k_neighbors: 每个节点最多保留的边数
    Returns:
        edge_feat: [B, E, 2*d_node] 有效边特征 (E = B*K*k)
        edge_idx:  [B, E, 2] 边索引 [from, to]
        E_adj_sparse: [B, K, K] 稀疏化后的邻接矩阵
    """
    B, K, d_node = V.shape
    
    # 每个节点保留 top-k 边 (排除自环)
    diag_mask = torch.eye(K, device=V.device).unsqueeze(0) * -1e9
    E_adj_masked = E_adj + diag_mask
    
    # Top-k 索引
    _, topk_idx = torch.topk(E_adj_masked, k=min(k_neighbors, K-1), dim=-1)  # [B, K, k]
    
    # 构建稀疏邻接
    E_adj_sparse = torch.zeros_like(E_adj)
    batch_idx = torch.arange(B, device=V.device).view(-1, 1, 1)
    node_idx = torch.arange(K, device=V.device).view(1, -1, 1)
    E_adj_sparse[batch_idx, node_idx, topk_idx] = 1.0
    
    # 提取有效边特征
    E_total = B * K * k_neighbors
    edge_feat_list = []
    edge_idx_list = []
    
    for b in range(B):
        for i in range(K):
            for j_idx in range(k_neighbors):
                j = topk_idx[b, i, j_idx]
                V_pair = torch.cat([V[b, i], V[b, j]], dim=0)  # [2*d_node]
                edge_feat_list.append(V_pair)
                edge_idx_list.append([i, j.item()])
    
    edge_feat = torch.stack(edge_feat_list).reshape(B, -1, 2 * d_node)
    
    return edge_feat, edge_idx_list, E_adj_sparse


class GraphConstructor(nn.Module):
    """场景图谱构建器
    
    输入: slot_features [B, K, d_model] + slot_masks [B, K, H_f, W_f]
    输出: SceneGraph 结构体
    
    内部流程:
        node_features = MLP(slot_features)
        edge_adj = EdgePredictor(node_features) → sigmoid
        top_k 稀疏化
        edge_types = TypePredictor(edge_features) → softmax
        topology_semantics = 从邻接矩阵推断每个节点拓扑类型
    """
    
    def __init__(self, d_model: int = 128, d_node: int = 64, num_types: int = 4):
        super().__init__()
        
        self.node_proj = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_node),
            nn.ReLU(),
        )
        
        self.edge_predictor = EdgePredictor(d_node)
        self.type_predictor = TypePredictor(d_node, num_types)
        
        self.register_buffer('topo_map', torch.tensor([
            [0, 1],  # 伴飞 → 分离
            [1, 0],  # 分离 → 伴飞
            [1, 2],  # 分离 → 包络
            [2, 1],  # 包络 → 分离
            [2, 3],  # 包络 → 遮挡
            [3, 2],  # 遮挡 → 包络
        ]))
    
    def forward(
        self,
        slot_features: torch.Tensor,
        slot_masks: torch.Tensor,
    ) -> tuple:
        """
        Returns:
            V:      [B, K, d_node] 节点特征
            E_adj:  [B, K, K] 加权邻接矩阵
            type_probs: [B, E, 4] 边类型概率
            edge_feat: [B, E, 2*d_node]
            topo_sem:  [B, K] 每个节点的拓扑类型
        """
        B, K, _ = slot_features.shape
        
        # 1. 节点特征投影
        V = self.node_proj(slot_features)  # [B, K, d_node]
        
        # 2. 边存在预测
        E_logit = self.edge_predictor(V)   # [B, K, K]
        
        # 对称化 + sigmoid
        # 注意: 先 sigmoid 再对称化可保证严格对称
        E_adj = torch.sigmoid(E_logit)
        E_adj = (E_adj + E_adj.transpose(-2, -1)) / 2.0
        
        # 3. 稀疏化: top-3 邻居
        edge_feat, edge_idx, E_adj_sparse = extract_effective_edges(V, E_adj)
        
        # 保证稀疏邻接矩阵严格对称
        E_adj_sparse = (E_adj_sparse + E_adj_sparse.transpose(-2, -1)) / 2.0
        
        # 4. 边类型预测
        type_logits = self.type_predictor(edge_feat)  # [B, E, 4]
        type_probs = F.softmax(type_logits, dim=-1)
        
        # 5. 推断每个节点的拓扑语义标签
        # 对每个节点, 取与其连接的边的 type_probs 的 argmax 均值
        topo_sem = self._infer_topo_semantics(E_adj_sparse, type_probs)
        
        return V, E_adj_sparse, type_probs, edge_feat, topo_sem
    
    def _infer_topo_semantics(
        self, E_adj: torch.Tensor, type_probs: torch.Tensor
    ) -> torch.Tensor:
        """从邻接矩阵和边类型推断每个节点的拓扑语义"""
        B, K = E_adj.shape[0], E_adj.shape[1]
        
        # 简化实现: 用 E_adj 中最大边权类型来赋每个节点的拓扑类型
        # 对每个节点 i, 找到与其相连的所有边, 取 type_probs 的期望
        topo_sem = torch.zeros(B, K, dtype=torch.long, device=E_adj.device)
        
        # 依次处理每个节点
        for b in range(B):
            for i in range(K):
                # 获取节点 i 的邻居
                neighbors = torch.where(E_adj[b, i] > 0.1)[0]
                if len(neighbors) == 0:
                    topo_sem[b, i] = 0  # 孤立节点 = 伴飞
                else:
                    # 取连接度最大的边的类型
                    max_nbr = E_adj[b, i].argmax()
                    type_idx = type_probs[b, i].argmax().item()
                    topo_sem[b, i] = type_idx
        
        return topo_sem
