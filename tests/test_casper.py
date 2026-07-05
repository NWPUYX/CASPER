"""CASPER 完整模型集成测试"""

import torch
import pytest


class TestCasperFull:
    """CASPER 完整链路集成测试"""
    
    def test_casper_creation(self):
        """验证模型可实例化"""
        from src.models.casper import CASPER
        
        model = CASPER(
            num_slots=4,
            slot_dim=64,
            slot_iters=2,
            d_node=32,
            d_task=64,
            num_memory_slots=8,
            d_out=64,
            d_time=16,
            tgat_layers=1,
            num_heads=2,
            heatmap_H=32,
            heatmap_W=32,
        )
        
        assert model is not None
        assert hasattr(model, 'mise')
        assert hasattr(model, 'osmb')
        assert hasattr(model, 'tg_causal')
        assert hasattr(model, 'predictor')
    
    def test_casper_single_step(self):
        """验证单帧输入输出形状"""
        from src.models.casper import CASPER
        
        model = CASPER(
            num_slots=4, slot_dim=64, slot_iters=2, d_node=32, d_task=64,
            num_memory_slots=8, d_out=64, d_time=16, tgat_layers=1, num_heads=2,
            heatmap_H=32, heatmap_W=32,
        )
        model.eval()
        
        image = torch.randn(1, 1, 256, 256)
        cmd = '简单跟踪'
        
        output = model.forward_step(image, cmd)
        
        # 检查输出
        assert len(output.heatmaps) > 0
        assert output.heatmaps[0].shape == (1, 32, 32), f"heatmap: {output.heatmaps[0].shape}"
        
        # 遮挡概率
        assert len(output.occlusion_probs) > 0
        
        # 场景图谱
        assert len(output.scene_graphs) > 0
        assert output.scene_graphs[0].node_features is not None
    
    def test_casper_sequence(self):
        """验证多帧序列输入"""
        from src.models.casper import CASPER
        
        model = CASPER(
            num_slots=4, slot_dim=64, slot_iters=2, d_node=32, d_task=64,
            num_memory_slots=8, d_out=64, d_time=16, tgat_layers=1, num_heads=2,
            heatmap_H=32, heatmap_W=32,
        )
        model.eval()
        
        T = 5
        frames = torch.randn(1, T, 1, 256, 256)
        cmds = [['简单跟踪'] * T]
        
        output, losses = model.forward_sequence(frames, cmds)
        
        assert len(output.heatmaps) == T
        assert len(output.scene_graphs) == T
        assert len(output.task_vectors) == T
    
    def test_casper_state_reset(self):
        """验证状态重置"""
        from src.models.casper import CASPER
        
        model = CASPER(
            num_slots=4, slot_dim=64, slot_iters=2, d_node=32, d_task=64,
            num_memory_slots=8, d_out=64, d_time=16, tgat_layers=1, num_heads=2,
            heatmap_H=32, heatmap_W=32,
        )
        model.eval()
        
        # 先跑两步
        img = torch.randn(1, 1, 256, 256)
        output1 = model.forward_step(img, '简单跟踪')
        output2 = model.forward_step(img, '干扰态')
        
        assert model.time_step == 2
        
        # 重置
        model.reset_state(1, 'cpu')
        assert model.time_step == 0
    
    def test_casper_different_commands(self):
        """验证不同跟踪指令"""
        from src.models.casper import CASPER
        
        model = CASPER(
            num_slots=4, slot_dim=64, slot_iters=2, d_node=32, d_task=64,
            num_memory_slots=8, d_out=64, d_time=16, tgat_layers=1, num_heads=2,
            heatmap_H=32, heatmap_W=32,
        )
        model.eval()
        
        img = torch.randn(1, 1, 256, 256)
        
        for cmd in ['截获', '简单跟踪', '干扰态', '重捕获']:
            output = model.forward_step(img, cmd)
            assert output.heatmaps[0].shape == (1, 32, 32)
            assert not torch.isnan(output.heatmaps[0]).any()
    
    def test_casper_full_pipeline_no_crash(self):
        """冒烟测试: 完整流水线不崩溃"""
        from src.models.casper import CASPER
        
        model = CASPER()
        model.eval()
        
        img = torch.randn(1, 1, 256, 256)
        
        try:
            output = model.forward_step(img, '简单跟踪')
            model.reset_state(1, 'cpu')
            output2 = model.forward_step(img, '干扰态')
        except Exception as e:
            pytest.fail(f"Forward pass failed: {e}")
    
    def test_casper_grad_flow(self):
        """验证梯度是否可回流 (训练模式)"""
        from src.models.casper import CASPER
        
        model = CASPER(
            num_slots=4, slot_dim=64, slot_iters=2, d_node=32, d_task=64,
            num_memory_slots=8, d_out=64, d_time=16, tgat_layers=1, num_heads=2,
            heatmap_H=32, heatmap_W=32,
        )
        model.train()
        
        img = torch.randn(1, 1, 256, 256)
        
        # 前向
        output = model.forward_step(img, '简单跟踪')
        
        # 取热力图, 构造一个假损失
        loss = output.heatmaps[0].sum()
        
        # 反向
        loss.backward()
        
        # 验证某些参数获得了梯度
        grads = [p.grad for p in model.mise.backbone.parameters() if p.grad is not None]
        assert len(grads) > 0, "No gradients flowing through backbone"
        
        grads_osmb = [p.grad for p in model.osmb.parameters() if p.grad is not None]
        assert len(grads_osmb) > 0, "No gradients flowing through OSMB" if len(list(model.osmb.parameters())) > 0 else "OSMB has no params"
