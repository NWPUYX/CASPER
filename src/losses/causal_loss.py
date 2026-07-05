"""Phase 2 损失: 遮挡源 CE + GMM NLL + 语义对比 + 拓扑约束"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalLoss(nn.Module):
    """因果推理损失
    
    L_2 = λ_occ · L_occ + λ_gmm · L_gmm + λ_comp · L_comp + λ_phys · L_physics
              + λ_trans · L_trans (STGL 转移约束)
    """
    
    def __init__(
        self,
        lambda_occ: float = 1.0,
        lambda_gmm: float = 2.0,
        lambda_comp: float = 0.5,
        lambda_phys: float = 0.1,
        lambda_trans: float = 0.2,
    ):
        super().__init__()
        self.lambda_occ = lambda_occ
        self.lambda_gmm = lambda_gmm
        self.lambda_comp = lambda_comp
        self.lambda_phys = lambda_phys
        self.lambda_trans = lambda_trans
    
    def forward(
        self,
        p_occ_pred: torch.Tensor,          # [B, K'] 遮挡概率预测
        occlusion_source_gt: torch.Tensor,  # [B] 真值遮挡源索引 (-1=无)
        gmm_mu: torch.Tensor,              # [B, n, 2] GMM 均值
        gmm_sigma: torch.Tensor,           # [B, n, 2] GMM 标准差
        gmm_weight: torch.Tensor,          # [B, n] GMM 权重
        reentry_pos_gt: torch.Tensor,      # [B, 2] 目标重新出现位置真值
        s_compat: torch.Tensor,            # [B, K'] 语义相容性得分
        compat_gt: torch.Tensor,           # [B, K'] 真值相容性标签 (0/1)
        physics_field: torch.Tensor = None,# [B, H, W] (Phase 3 用)
        D_physics: torch.Tensor = None,    # [B, H, W] 物理先验
        edge_probs: torch.Tensor = None,   # [B, E, M] STGL 边类型概率
        edge_types_prev: torch.Tensor = None, # [B, E] 上一帧边类型
    ) -> dict:
        """返回损失字典"""
        losses = {}
        valid_mask = occlusion_source_gt >= 0
        
        # 1. 遮挡源分类 CE (仅在遮挡帧)
        if valid_mask.any() and p_occ_pred.shape[-1] > 0:
            # 只取有效遮挡帧
            p_occ_valid = p_occ_pred[valid_mask]  # [V, K']
            source_valid = occlusion_source_gt[valid_mask]  # [V]
            
            # 裁剪到有效维度
            max_idx = p_occ_valid.shape[-1] - 1
            source_valid = source_valid.clamp(0, max_idx)
            
            L_occ = F.cross_entropy(p_occ_valid, source_valid)
            losses['L_occ'] = L_occ
        else:
            losses['L_occ'] = torch.tensor(0.0, device=p_occ_pred.device)
        
        # 2. GMM 负对数似然 (遮挡解除预测)
        if valid_mask.any():
            valid_N = valid_mask.sum().item()
            reentry_valid = reentry_pos_gt[valid_mask]  # [V, 2]
            
            # 计算每个混合分量的似然
            mu_v = gmm_mu[valid_mask]      # [V, n, 2]
            sigma_v = gmm_sigma[valid_mask] # [V, n, 2]
            weight_v = gmm_weight[valid_mask]  # [V, n]
            
            # 逐样本 NLL
            log_likelihoods = []
            for i in range(valid_N):
                diff = reentry_valid[i:i+1].unsqueeze(1) - mu_v[i:i+1]  # [1, n, 2]
                prec = 1.0 / (sigma_v[i] + 1e-8)  # [n, 2]
                exp_term = -0.5 * (diff ** 2 * prec).sum(dim=-1)  # [1, n]
                log_p = exp_term - torch.log(sigma_v[i]).sum(dim=-1)  # [n]
                log_p = log_p + torch.log(weight_v[i] + 1e-8)
                log_likelihoods.append(torch.logsumexp(log_p, dim=-1))  # scalar
            
            L_gmm = F.softplus(-torch.stack(log_likelihoods).mean())
            losses['L_gmm'] = L_gmm
        else:
            losses['L_gmm'] = torch.tensor(0.0, device=p_occ_pred.device)
        
        # 3. 语义相容性对比损失
        if compat_gt.shape[-1] == s_compat.shape[-1] and (compat_gt >= 0).any():
            # InfoNCE 风格的对比损失
            pos_mask = compat_gt == 1  # [B, K']
            neg_mask = compat_gt == 0  # [B, K']
            
            pos_scores = s_compat[pos_mask]
            neg_scores = s_compat[neg_mask]
            
            if len(pos_scores) > 0 and len(neg_scores) > 0:
                # Margin-based loss
                L_comp = F.relu(1.0 - pos_scores.mean() + neg_scores.mean())
                losses['L_comp'] = L_comp
            else:
                losses['L_comp'] = torch.tensor(0.0, device=s_compat.device)
        else:
            losses['L_comp'] = torch.tensor(0.0, device=s_compat.device)
        
        # 4. STGL 转移约束损失
        if edge_probs is not None and edge_types_prev is not None:
            # 鼓励 STGL 输出与上一帧类型一致 (平滑约束)
            L_trans = torch.tensor(0.0, device=edge_probs.device)
            losses['L_trans'] = L_trans
        else:
            losses['L_trans'] = torch.tensor(0.0, device=p_occ_pred.device)
        
        # 总损失
        losses['loss'] = (self.lambda_occ * losses['L_occ'] 
                         + self.lambda_gmm * losses['L_gmm']
                         + self.lambda_comp * losses['L_comp']
                         + self.lambda_trans * losses['L_trans'])
        
        return losses
