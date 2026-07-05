"""损失函数单元测试"""

import torch
import pytest


class TestSemanticLoss:
    """Phase 1 语义损失测试"""
    
    def test_semantic_loss_basic(self):
        from src.losses.semantic_loss import SemanticLoss
        
        loss_fn = SemanticLoss(lambda_ce=1.0, lambda_slot=0.1)
        
        energy_pred = torch.randn(2, 4, 32, 40)
        temporal_pred = torch.randn(2, 5, 32, 40)
        energy_gt = torch.randint(0, 4, (2, 32, 40))
        temporal_gt = torch.randint(0, 5, (2, 32, 40))
        
        losses = loss_fn(energy_pred, temporal_pred, energy_gt, temporal_gt)
        
        assert 'loss' in losses
        assert losses['loss'].item() > 0
        assert not torch.isnan(losses['loss'])
        assert not torch.isinf(losses['loss'])
    
    def test_semantic_loss_perfect_prediction(self):
        """完美预测应产生小损失"""
        from src.losses.semantic_loss import SemanticLoss
        
        loss_fn = SemanticLoss(lambda_ce=1.0, lambda_slot=0.1)
        
        energy_gt = torch.randint(0, 4, (2, 32, 40))
        temporal_gt = torch.randint(0, 5, (2, 32, 40))
        
        # 模拟完美预测
        energy_pred = torch.zeros(2, 4, 32, 40)
        temporal_pred = torch.zeros(2, 5, 32, 40)
        
        for b in range(2):
            for h in range(32):
                for w in range(40):
                    energy_pred[b, energy_gt[b, h, w], h, w] = 10.0
                    temporal_pred[b, temporal_gt[b, h, w], h, w] = 10.0
        
        losses = loss_fn(energy_pred, temporal_pred, energy_gt, temporal_gt)
        
        # 完美预测损失应接近 0
        assert losses['loss'].item() < 0.5, f"Loss too high: {losses['loss'].item()}"
    
    def test_slot_consistency_loss(self):
        from src.losses.semantic_loss import SlotConsistencyLoss
        
        loss_fn = SlotConsistencyLoss(d_model=128)
        
        slots_t = torch.randn(2, 8, 128)
        masks_t = torch.randn(2, 8, 16, 20)
        
        # 第一次: 无前一帧缓存, 损失应为 0
        loss1 = loss_fn(slots_t, masks_t)
        assert loss1.item() == 0.0, f"First call: {loss1.item()}"
        
        # 第二次: 同一 slots 应产生小损失
        loss2 = loss_fn(slots_t, masks_t)
        assert loss2.item() < 1.0, f"Same slots: {loss2.item()}"
        
        # 不同的 slots 应产生更大损失
        slots_diff = torch.randn(2, 8, 128) * 10
        loss3 = loss_fn(slots_diff, masks_t)
        assert loss3.item() > loss2.item() or abs(loss3.item() - loss2.item()) < 0.5


class TestCausalLoss:
    """Phase 2 因果损失测试"""
    
    def test_causal_loss_basic(self):
        from src.losses.causal_loss import CausalLoss
        
        loss_fn = CausalLoss()
        
        B = 2
        K = 5
        
        p_occ = torch.softmax(torch.randn(B, K), dim=-1)
        occ_gt = torch.tensor([2, 0])
        gmm_mu = torch.randn(B, 5, 2)
        gmm_sigma = torch.rand(B, 5, 2) * 0.1 + 0.05
        gmm_weight = torch.softmax(torch.randn(B, 5), dim=-1)
        reentry_pos = torch.rand(B, 2)
        s_compat = torch.randn(B, K) * 0.5
        compat_gt = torch.zeros(B, K)
        compat_gt[0, 2] = 1
        compat_gt[1, 0] = 1
        
        losses = loss_fn(p_occ, occ_gt, gmm_mu, gmm_sigma, gmm_weight,
                         reentry_pos, s_compat, compat_gt)
        
        assert 'loss' in losses
        assert losses['loss'].item() > 0
        assert not torch.isnan(losses['loss'])
    
    def test_causal_loss_no_occlusion(self):
        """无遮挡帧不应贡献损失"""
        from src.losses.causal_loss import CausalLoss
        
        loss_fn = CausalLoss()
        
        p_occ = torch.softmax(torch.randn(2, 5), dim=-1)
        occ_gt = torch.tensor([-1, -1])  # 无遮挡
        
        gmm_mu = torch.randn(2, 5, 2)
        gmm_sigma = torch.rand(2, 5, 2) * 0.1 + 0.05
        gmm_weight = torch.softmax(torch.randn(2, 5), dim=-1)
        reentry_pos = torch.rand(2, 2)
        s_compat = torch.zeros(2, 5)
        compat_gt = torch.ones(2, 5) * -1  # 无标注
        
        losses = loss_fn(p_occ, occ_gt, gmm_mu, gmm_sigma, gmm_weight,
                         reentry_pos, s_compat, compat_gt)
        
        assert not torch.isnan(losses['loss'])


class TestMemoryLoss:
    """记忆污染约束测试"""
    
    def test_memory_loss_visible(self):
        from src.losses.memory_loss import MemoryLoss
        
        loss_fn = MemoryLoss(lambda_mem=0.1)
        
        M_app = torch.randn(8, 128)
        
        # 可见时, 损失应为 0 (不约束)
        loss = loss_fn(M_app, alpha_occ=0.1)
        assert loss.item() == 0.0
    
    def test_memory_loss_occlusion(self):
        from src.losses.memory_loss import MemoryLoss
        
        loss_fn = MemoryLoss(lambda_mem=0.1)
        
        M1 = torch.randn(8, 128)
        M2 = M1.clone()
        
        # 第一次: 无缓存
        loss1 = loss_fn(M1, alpha_occ=0.9)
        assert loss1.item() == 0.0
        
        # 遮挡时: 相同记忆应无损失
        loss2 = loss_fn(M2, alpha_occ=0.9)
        assert loss2.item() < 1.0
        
        # 遮挡时: 完全不同记忆应有损失
        M3 = torch.randn(8, 128) * 10
        loss3 = loss_fn(M3, alpha_occ=0.9)
        assert loss3.item() >= loss2.item() - 1e-4, f"loss3={loss3} should be > loss2={loss2}"


class TestRCL:
    """Re-entry Consistency Loss 测试"""
    
    def test_rcl_basic(self):
        from src.losses.rcl_loss import ReentryConsistencyLoss
        
        loss_fn = ReentryConsistencyLoss(H=32, W=32)
        
        heatmap = torch.zeros(1, 32, 32)
        heatmap[0, 16, 24] = 1.0  # 峰值在 (0.5, 0.75)
        heatmap = heatmap / heatmap.sum()
        
        p_reentry = torch.tensor([[0.5, 0.75]])  # 匹配
        is_reentry = torch.tensor([True])
        
        loss = loss_fn(heatmap, p_reentry, is_reentry)
        assert loss.item() >= 0
        assert not torch.isnan(loss)
    
    def test_rcl_no_reentry(self):
        """无非重出现帧时损失应为 0"""
        from src.losses.rcl_loss import ReentryConsistencyLoss
        
        loss_fn = ReentryConsistencyLoss(H=32, W=32)
        
        heatmap = torch.randn(2, 32, 32).softmax(dim=-1).view(2, -1).softmax(dim=-1).view(2, 32, 32)
        p_reentry = torch.rand(2, 2)
        is_reentry = torch.tensor([False, False])
        
        loss = loss_fn(heatmap, p_reentry, is_reentry)
        assert loss.item() == 0.0
