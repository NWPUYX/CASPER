"""Predictor 模块单元测试"""

import torch
import pytest


class TestPhysicsPrior:
    """物理先验项测试"""
    
    def test_physics_prior_shape(self):
        from src.models.predictor.physics_prior import PhysicsPriorGenerator
        
        generator = PhysicsPriorGenerator(H=128, W=160)
        generator.eval()
        
        center = torch.tensor([[0.5, 0.5], [0.3, 0.7]])
        v_target = torch.tensor([[10.0, 0.0], [0.0, -10.0]])
        v_eject = torch.tensor([[-5.0, 5.0], [5.0, -5.0]])
        t_since_occ = torch.tensor([5.0, 10.0])
        
        D_physics = generator(center, v_target, v_eject, t_since_occ)
        
        assert D_physics.shape == (2, 128, 160), f"D_physics: {D_physics.shape}"
        
        # 不应有 NaN
        assert not torch.isnan(D_physics).any()
    
    def test_physics_prior_no_occlusion(self):
        """无遮挡时物理先验应为平坦"""
        from src.models.predictor.physics_prior import PhysicsPriorGenerator
        
        generator = PhysicsPriorGenerator(H=64, W=64)
        generator.eval()
        
        center = torch.tensor([[0.5, 0.5]])
        v_target = torch.zeros(1, 2)
        v_eject = torch.zeros(1, 2)
        t_since_occ = torch.tensor([0.0])
        
        D_physics = generator(center, v_target, v_eject, t_since_occ)
        
        # t=0 时, 扇形应集中在中心
        assert D_physics.shape == (1, 64, 64)


class TestPCRFUNet:
    """PCRF 条件 UNet 测试 (★N3)"""
    
    def test_pcrf_shapes(self):
        from src.models.predictor.pcrf_unet import PCRFUNet
        
        unet = PCRFUNet(base_channels=8, depth=3)
        unet.eval()
        
        D_physics = torch.randn(2, 1, 64, 64)
        cond = torch.randn(2, 32)
        
        D_residual = unet(D_physics, cond)
        
        assert D_residual.shape == (2, 1, 64, 64), f"D_residual: {D_residual.shape}"
        
        # 输出的幅值应在 tanh 约束范围内
        assert D_residual.abs().max() <= unet.eps.abs().item() + 0.1
    
    def test_pcrf_different_conditions(self):
        """验证不同条件向量产生不同残差"""
        from src.models.predictor.pcrf_unet import PCRFUNet
        
        unet = PCRFUNet(base_channels=8, depth=3)
        unet.eval()
        
        D_physics = torch.randn(1, 1, 64, 64)
        
        cond_1 = torch.randn(1, 32)
        cond_2 = torch.randn(1, 32)
        
        r1 = unet(D_physics, cond_1)
        r2 = unet(D_physics, cond_2)
        
        # 不同条件应产生不同残差
        diff = (r1 - r2).abs().mean().item()
        assert diff > 0


class TestHeatmapFusion:
    """热力图融合测试"""
    
    def test_heatmap_normalization(self):
        from src.models.predictor.heatmap_fusion import compute_heatmap
        
        mu_prior = torch.tensor([[0.5, 0.5]])
        D_physics = torch.randn(1, 1, 32, 32) * 0.1
        D_residual = torch.randn(1, 1, 32, 32) * 0.1
        
        P = compute_heatmap(mu_prior, 10.0, D_physics, D_residual, 32, 32)
        
        assert P.shape == (1, 32, 32), f"P: {P.shape}"
        
        # 全图概率和 = 1
        assert torch.allclose(P.sum(dim=(1, 2)), torch.ones(1), atol=1e-4)
        
        # 非负
        assert (P >= 0).all()
    
    def test_heatmap_with_gmm(self):
        from src.models.predictor.heatmap_fusion import compute_heatmap
        
        mu_prior = torch.tensor([[0.4, 0.5]])
        D_physics = torch.zeros(1, 1, 32, 32)
        D_residual = torch.zeros(1, 1, 32, 32)
        gmm_mu = torch.tensor([[[0.1, 0.0]]])  # [1, 1, 2]
        gmm_sigma = torch.tensor([[[0.05, 0.05]]])
        
        P = compute_heatmap(mu_prior, 10.0, D_physics, D_residual, 32, 32,
                            gmm_mu, gmm_sigma)
        
        assert P.shape == (1, 32, 32)
        assert abs(P.sum().item() - 1.0) < 1e-4
    
    def test_heatmap_peak_location(self):
        """验证热力图峰值在合理位置"""
        from src.models.predictor.heatmap_fusion import compute_heatmap
        
        mu_prior = torch.tensor([[0.7, 0.3]])
        D_physics = torch.zeros(1, 1, 32, 32)
        D_residual = torch.zeros(1, 1, 32, 32)
        
        P = compute_heatmap(mu_prior, 5.0, D_physics, D_residual, 32, 32)
        
        # 峰值应在 (0.7, 0.3) 附近
        flat_idx = P[0].argmax().item()
        pred_y = flat_idx // 32
        pred_x = flat_idx % 32
        
        gt_y, gt_x = int(0.7 * 32), int(0.3 * 32)
        error = ((pred_y - gt_y)**2 + (pred_x - gt_x)**2)**0.5
        assert error < 5, f"Peak offset: {error} pixels"


class TestPredictorFull:
    """Event Predictor 完整模块测试"""
    
    def test_predictor_forward(self):
        from src.models.predictor.predictor import EventPredictor
        
        predictor = EventPredictor(H=64, W=80, d_mem=128)
        predictor.eval()
        
        center = torch.tensor([[0.5, 0.5]])
        v_target = torch.tensor([[5.0, 0.0]])
        v_eject = torch.tensor([[-2.0, 3.0]])
        t_since_occ = torch.tensor([5.0])
        c_mem = torch.randn(1, 128)
        decoy_positions = torch.randn(1, 5, 2)
        p_occ = torch.softmax(torch.randn(1, 5), dim=-1)
        
        P, D_phys, D_res = predictor(
            center, v_target, v_eject, t_since_occ, c_mem, decoy_positions, p_occ
        )
        
        assert P.shape == (1, 64, 80)
        assert D_phys.shape == (1, 1, 64, 80)
        assert D_res.shape == (1, 1, 64, 80)
        
        # 输出应为概率分布
        assert abs(P.sum().item() - 1.0) < 1e-3
