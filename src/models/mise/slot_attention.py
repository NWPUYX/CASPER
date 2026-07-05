"""ISI-Binding Slot Attention ★ 核心创新 1

跨实体可见性传播的 slot 绑定机制。
在标准 slot attention 的像素→slot 交叉注意力之外,
额外注入目标→干扰的跨 slot 交叉注意力分支,
使目标 slot 在全遮挡时仍能通过干扰 slot 维持隐状态更新。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class ISIBindingSlotAttention(nn.Module):
    """ISI-Binding (Interference-Slot Interaction Binding) Slot Attention
    
    架构:
        标准像素→slot 交叉注意力 (可见依赖)
        + 跨 slot 交叉注意力 (遮挡依赖, 目标→干扰)
        -> α_occ 插值融合两个更新
        
        约定: slot 0 = 目标, slot 1..K-2 = 干扰源, slot K-1 = 背景
    """
    
    def __init__(
        self,
        num_slots: int = 8,
        d_model: int = 128,
        num_iters: int = 3,
        eps: float = 1e-8,
        pixel_feature_dim: int = 1280 + 4 + 48,  # F_high(1280) + topo_feat(4) + F_low projected
        # 实际 pixel 特征 = F_high(1280) + topo(4) + F_low projected(48) = 1332
    ):
        super().__init__()
        self.num_slots = num_slots
        self.d_model = d_model
        self.num_iters = num_iters
        self.eps = eps
        
        # slot 初始化: 可学习的 slot 先验
        self.slot_embed = nn.Parameter(torch.randn(1, num_slots, d_model))
        nn.init.normal_(self.slot_embed, mean=0, std=0.02)
        
        # 像素特征投影: 将像素特征投影到 slot 空间
        self.pixel_proj = nn.Sequential(
            nn.LayerNorm(pixel_feature_dim),
            nn.Linear(pixel_feature_dim, d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model),
        )
        
        # 像素→slot 交叉注意力中的 QKV 投影
        self.slot_q_proj = nn.Linear(d_model, d_model)
        self.pixel_k_proj = nn.Linear(d_model, d_model)
        self.pixel_v_proj = nn.Linear(d_model, d_model)
        
        # 跨 slot 交叉注意力 (目标→干扰) 的 QKV 投影
        self.cross_q_proj = nn.Linear(d_model, d_model)
        self.cross_k_proj = nn.Linear(d_model, d_model)
        self.cross_v_proj = nn.Linear(d_model, d_model)
        
        # GRU 更新
        self.gru = nn.GRUCell(d_model, d_model)
        
        # LayerNorm
        self.norm = nn.LayerNorm(d_model)
    
    def forward(
        self,
        pixel_features: torch.Tensor,
        F_low: torch.Tensor,
        topo_feat: torch.Tensor,
        alpha_occ: torch.Tensor,
        target_idx: int = 0,
    ) -> tuple:
        """ISI-Binding Slot Attention 前向传播
        
        Args:
            pixel_features: [B, C_pixel, H_f, W_f] 像素特征 (来自 ASPP)
            F_low:          [B, 48, H_low, W_low]  低层空间特征
            topo_feat:      [B, 4, H_f, W_f]      拓扑特征图
            alpha_occ:      [B, d_model] 或 [B, 1]  遮挡置信度向量
            target_idx:     目标 slot 的约定索引 (默认 0)
        Returns:
            slots:          [B, num_slots, d_model] 更新后的 slot 特征
            attn_map:       [B, num_slots, N]       像素注意力图
            cross_attn:     [B, 1, num_slots-2]     跨 slot 注意力 (目标→干扰)
            slot_masks:     [B, num_slots, H_f, W_f] slot 空间掩码
        """
        B = pixel_features.shape[0]
        
        # ---- 1. 像素特征投影 ----
       # 兼容两种调用方式:
        #   - MISE: 传入 F_high(1280), 需要内部拼接 topo + F_low
        #   - 测试/外部: 已传入完整 1280+4+48 像素特征
        expected_dim = self.pixel_proj[0].normalized_shape[0]
        if pixel_features.shape[1] != expected_dim:
            # 内部补齐 topo_feat 与 F_low 上采样特征
            topo_feat_resized = F.interpolate(topo_feat, size=pixel_features.shape[-2:],
                                              mode='bilinear', align_corners=False)
            F_low_resized = F.interpolate(F_low, size=pixel_features.shape[-2:],
                                          mode='bilinear', align_corners=False)
            pixel_features = torch.cat([pixel_features, topo_feat_resized, F_low_resized], dim=1)
        # 否则已传入 1332 维完整特征，内部不再拼接
        
        pix_feat = pixel_features  # [B, expected_dim, H_f, W_f]
        
        # flatten spatial dims
        _, C, H_f, W_f = pix_feat.shape
        N = H_f * W_f  # 像素数
        pix_feat_flat = pix_feat.flatten(2).permute(0, 2, 1)  # [B, N, C]
        
        # 投影到 slot 空间
        pix_proj = self.pixel_proj(pix_feat_flat)  # [B, N, d_model]
        
        # ---- 2. Slot 初始化 ----
        # 使用全局均值作为初始 context
        context = pix_proj.mean(dim=1, keepdim=True)  # [B, 1, d_model]
        slots = self.slot_embed.expand(B, -1, -1) + context
        
        # 构建干扰 slot 索引列表 (排除目标和背景)
        decoy_indices = list(range(1, self.num_slots - 1))  # slot 1..K-2
        
        # ---- 3. 迭代更新 ----
        attn_map = None
        cross_attn = None
        
        for _ in range(self.num_iters):
            # --- 3a. 标准像素→slot 交叉注意力 ---
            slots_prev = slots
            
            # QKV 投影
            q = self.slot_q_proj(slots)             # [B, K, d]
            k = self.pixel_k_proj(pix_proj)          # [B, N, d]
            v = self.pixel_v_proj(pix_proj)          # [B, N, d]
            
            # 注意力计算
            attn_logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_model)
            attn = F.softmax(attn_logits, dim=-1)    # [B, K, N]
            
            # 注意力加权更新
            updates = torch.matmul(attn, v)           # [B, K, d]
            
            # --- 3b. 跨 slot 交叉注意力 (目标→干扰) ★创新点 ---
            # 仅对目标 slot 执行
            q_target = self.cross_q_proj(slots[:, target_idx:target_idx+1])  # [B, 1, d]
            
            if len(decoy_indices) > 0:
                k_decoy = self.cross_k_proj(slots[:, decoy_indices])         # [B, K', d]
                v_decoy = self.cross_v_proj(slots[:, decoy_indices])         # [B, K', d]
                
                cross_logits = torch.matmul(q_target, k_decoy.transpose(-2, -1)) / math.sqrt(self.d_model)
                cross_attn = F.softmax(cross_logits, dim=-1)                 # [B, 1, K']
                cross_update = torch.matmul(cross_attn, v_decoy)             # [B, 1, d]
            else:
                cross_update = torch.zeros_like(q_target)
                cross_attn = torch.zeros(B, 1, 1, device=slots.device)
            
            # --- 3c. α_occ 驱动融合 --- ★创新点
            # alpha_occ 兼容 [B], [B, 1], [B, d_model] 输入,
            # 先展平为 [B] 标量门控, 再广播到 [B, 1, d_model]
            alpha_occ = alpha_occ.reshape(B, -1).mean(dim=-1, keepdim=True)  # [B, 1]
            alpha_occ = alpha_occ.unsqueeze(-1).expand(-1, -1, self.d_model)  # [B, 1, d_model]
            
            # 对目标 slot: 融合像素更新和跨实体更新
            update_target = ((1.0 - alpha_occ) * updates[:, target_idx:target_idx+1]
                           + alpha_occ * cross_update)
            
            # 对非目标 slot: 保持标准像素更新
            updates_final = updates.clone()
            updates_final[:, target_idx:target_idx+1] = update_target
            
            # --- 3d. GRU 更新 ---
            updates_flat = updates_final.reshape(-1, self.d_model)  # [B*K, d]
            slots_flat = slots_prev.reshape(-1, self.d_model)       # [B*K, d]
            
            slots_new_flat = self.gru(updates_flat, slots_flat)
            slots = slots_new_flat.reshape(B, -1, self.d_model)
            slots = self.norm(slots)
            
            # 保存最后一次迭代的注意力图用于可视化
            attn_map = attn
        
        # ---- 4. 生成 slot masks ----
        attn_map = attn_map.detach()
        slot_masks = attn_map.reshape(B, self.num_slots, H_f, W_f)
        
        return slots, attn_map, cross_attn, slot_masks
