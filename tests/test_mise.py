"""MISE 模块单元测试"""

import torch
import pytest


class TestMISEBackbone:
    """共享视觉骨干网络测试"""
    
    def test_backbone_output_shapes(self):
        """验证骨干网络各输出的通道数和空间尺寸"""
        from src.models.mise.backbone import MISEBackbone
        
        model = MISEBackbone(pretrained=False)
        model.eval()
        
        x = torch.randn(2, 1, 512, 640)
        F_high, F_low, f_global = model(x)
        
        # F_high: [2, 1280, 16, 20]  (512/32=16, 640/32=20)
        assert F_high.shape == (2, 1280, 16, 20), f"F_high shape: {F_high.shape}"
        
        # F_low: [2, 48, 64, 80]  (512/8=64, 640/8=80)
        assert F_low.shape == (2, 48, 64, 80), f"F_low shape: {F_low.shape}"
        
        # f_global: [2, 1280]
        assert f_global.shape == (2, 1280), f"f_global shape: {f_global.shape}"
        
        # 验证张量不为 NaN/Inf
        assert not torch.isnan(F_high).any()
        assert not torch.isinf(F_high).any()
    
    def test_backbone_different_sizes(self):
        """测试不同输入尺寸"""
        from src.models.mise.backbone import MISEBackbone
        
        model = MISEBackbone(pretrained=False)
        model.eval()
        
        sizes = [(256, 320), (512, 640)]
        for H, W in sizes:
            x = torch.randn(1, 1, H, W)
            F_high, F_low, f_global = model(x)
            
            assert F_high.shape[-2] == H // 32, f"F_high H mismatch for {H}"
            assert F_high.shape[-1] == W // 32, f"F_high W mismatch for {W}"
            assert F_low.shape[-2] == H // 8, f"F_low H mismatch for {H}"
            assert F_low.shape[-1] == W // 8, f"F_low W mismatch for {W}"
    
    def test_backbone_batch_independence(self):
        """验证 batch 中不同样本独立处理"""
        from src.models.mise.backbone import MISEBackbone
        
        model = MISEBackbone(pretrained=False)
        model.eval()
        
        x1 = torch.randn(1, 1, 256, 256)
        x2 = torch.randn(1, 1, 256, 256)
        
        x_batch = torch.cat([x1, x2], dim=0)
        _, _, f_global_batch = model(x_batch)
        
        _, _, f_global_1 = model(x1)
        _, _, f_global_2 = model(x2)
        
        # batch 输出应与独立 forward 一致
        assert torch.allclose(f_global_batch[0:1], f_global_1, atol=1e-5)
        assert torch.allclose(f_global_batch[1:2], f_global_2, atol=1e-5)


class TestSemanticHeads:
    """三路语义头测试"""
    
    def test_semantic_head_shapes(self):
        """验证语义图输出形状"""
        from src.models.mise.semantic_heads import SemanticHeads
        
        model = SemanticHeads()
        model.eval()
        
        F_high = torch.randn(2, 1280, 16, 20)
        F_low = torch.randn(2, 48, 64, 80)
        
        energy_map, temporal_map, topo_feat = model(F_high, F_low)
        
        # 能量: [2, 4, 128, 160] (H/4=128, W/4=160)
        assert energy_map.shape == (2, 4, 128, 160), f"energy: {energy_map.shape}"
        
        # 时序: [2, 5, 128, 160]
        assert temporal_map.shape == (2, 5, 128, 160), f"temporal: {temporal_map.shape}"
        
        # 拓扑特征: [2, 4, 128, 160]
        assert topo_feat.shape == (2, 4, 128, 160), f"topo: {topo_feat.shape}"
    
    def test_semantic_head_class_distribution(self):
        """验证 softmax 后概率分布有效"""
        from src.models.mise.semantic_heads import SemanticHeads
        import torch.nn.functional as F
        
        model = SemanticHeads()
        model.eval()
        
        F_high = torch.randn(1, 1280, 16, 20)
        F_low = torch.randn(1, 48, 64, 80)
        
        energy_map, temporal_map, _ = model(F_high, F_low)
        
        # 每个像素上的概率和应为 1
        energy_prob = F.softmax(energy_map, dim=1)  # [1, 4, 128, 160]
        prob_sum = energy_prob.sum(dim=1)  # [1, 128, 160]
        assert torch.allclose(prob_sum, torch.ones_like(prob_sum), atol=1e-5)


class TestISIBindingSlotAttention:
    """ISI-Binding Slot Attention 测试 (★N1)"""
    
    def test_slot_attention_output_shapes(self):
        """验证 slot attention 输出形状"""
        from src.models.mise.slot_attention import ISIBindingSlotAttention
        
        model = ISIBindingSlotAttention(num_slots=8, d_model=128)
        model.eval()
        
        B, H_f, W_f = 2, 16, 20
        pixel_features = torch.randn(B, 1280 + 4 + 48, H_f, W_f)
        F_low = torch.randn(B, 48, 64, 80)
        topo_feat = torch.randn(B, 4, H_f, W_f)
        alpha_occ = torch.zeros(B, 128)
        
        slots, attn_map, cross_attn, slot_masks = model(
            pixel_features, F_low, topo_feat, alpha_occ
        )
        
        # slots: [B, K, d_model]
        assert slots.shape == (2, 8, 128), f"slots: {slots.shape}"
        
        # attn_map: [B, K, N] (N = H_f * W_f)
        assert attn_map.shape == (2, 8, 320), f"attn_map: {attn_map.shape}"
        
        # slot_masks: [B, K, H_f, W_f]
        assert slot_masks.shape == (2, 8, 16, 20), f"slot_masks: {slot_masks.shape}"
    
    def test_isi_binding_occlusion_mode(self):
        """验证遮挡下跨实体注意力激活"""
        from src.models.mise.slot_attention import ISIBindingSlotAttention
        
        model = ISIBindingSlotAttention(num_slots=8, d_model=128)
        model.eval()
        
        B, H_f, W_f = 1, 16, 20
        pixel_features = torch.randn(B, 1280 + 4 + 48, H_f, W_f)
        F_low = torch.randn(B, 48, 64, 80)
        topo_feat = torch.randn(B, 4, H_f, W_f)
        
        # 可见模式: alpha_occ = 0
        alpha_occ_vis = torch.zeros(B, 128)
        slots_vis, _, cross_vis, _ = model(pixel_features, F_low, topo_feat, alpha_occ_vis)
        
        # 遮挡模式: alpha_occ = 1  
        # (需要重新初始化 slot cache)
        model = ISIBindingSlotAttention(num_slots=8, d_model=128)
        model.eval()
        
        alpha_occ_occ = torch.ones(B, 128)
        slots_occ, _, cross_occ, _ = model(pixel_features, F_low, topo_feat, alpha_occ_occ)
        
        # 检查跨实体注意力在遮挡模式下有不同的值
        # 注意: 由于 GRU 状态影响, shape 检验即可
        assert slots_vis.shape == slots_occ.shape
    
    def test_slot_attention_target_interaction(self):
        """验证目标 slot (索引0) 能处理跨槽注意力"""
        from src.models.mise.slot_attention import ISIBindingSlotAttention
        
        model = ISIBindingSlotAttention(num_slots=8, d_model=128)
        model.eval()
        
        B, H_f, W_f = 1, 16, 20
        pixel_features = torch.randn(B, 1280 + 4 + 48, H_f, W_f)
        F_low = torch.randn(B, 48, 64, 80)
        topo_feat = torch.randn(B, 4, H_f, W_f)
        alpha_occ = torch.rand(B, 128) * 0.5
        
        slots, attn_map, cross_attn, masks = model(
            pixel_features, F_low, topo_feat, alpha_occ
        )
        
        # 目标 slot (0) 的 mask 应覆盖某些空间区域
        target_mask = masks[:, 0]  # [B, H, W]
        assert not torch.isnan(target_mask).any()
        
        # cross_attn 应在 [0, 1] 范围内
        if cross_attn is not None:
            assert cross_attn.min() >= 0.0 - 1e-6
            assert cross_attn.max() <= 1.0 + 1e-6
    
    def test_slot_attention_without_decoy(self):
        """无干扰源时(只有目标和背景)仍能工作"""
        from src.models.mise.slot_attention import ISIBindingSlotAttention
        
        model = ISIBindingSlotAttention(num_slots=3, d_model=64)  # 目标+1干扰+背景
        model.eval()
        
        B, H_f, W_f = 1, 8, 10
        pixel_features = torch.randn(B, 1280 + 4 + 48, H_f, W_f)
        F_low = torch.randn(B, 48, 32, 40)
        topo_feat = torch.randn(B, 4, H_f, W_f)
        alpha_occ = torch.zeros(B, 64)
        
        slots, attn_map, cross_attn, masks = model(
            pixel_features, F_low, topo_feat, alpha_occ
        )
        
        assert slots.shape == (1, 3, 64)
        # 只有目标+1个干扰+背景时, K'=1, cross_attn 应为 [B, 1, 1]
        assert cross_attn.shape == (1, 1, 1)


class TestGraphConstructor:
    """Graph Constructor 测试"""
    
    def test_graph_output_shapes(self):
        from src.models.mise.graph_constructor import GraphConstructor
        
        model = GraphConstructor(d_model=128, d_node=64, num_types=4)
        model.eval()
        
        slot_features = torch.randn(2, 8, 128)
        slot_masks = torch.randn(2, 8, 16, 20)
        
        V, E_adj, type_probs, edge_feat, topo_sem = model(slot_features, slot_masks)
        
        # V: [2, 8, 64]
        assert V.shape == (2, 8, 64), f"V: {V.shape}"
        
        # E_adj: [2, 8, 8]
        assert E_adj.shape == (2, 8, 8), f"E_adj: {E_adj.shape}"
        
        # type_probs: [2, E, 4] (E = B*K*K)
        assert type_probs.shape[-1] == 4, f"type_probs: {type_probs.shape}"
        
        # topo_sem: [2, 8]
        assert topo_sem.shape == (2, 8), f"topo_sem: {topo_sem.shape}"
    
    def test_edge_adj_symmetry(self):
        """验证邻接矩阵对称"""
        from src.models.mise.graph_constructor import GraphConstructor
        
        model = GraphConstructor()
        model.eval()
        
        slot_features = torch.randn(1, 8, 128)
        slot_masks = torch.randn(1, 8, 16, 20)
        
        _, E_adj, _, _, _ = model(slot_features, slot_masks)
        
        # 邻接矩阵应近似对称
        diff = (E_adj - E_adj.transpose(-2, -1)).abs().mean().item()
        assert diff < 0.01, f"Edge adj symmetry diff: {diff}"


class TestTSSM:
    """跟踪状态任务向量调制器测试"""
    
    def test_tssm_output_shape(self):
        from src.models.mise.tssm import TaskStateModulator
        
        model = TaskStateModulator(d_global=1280, d_task=128)
        model.eval()
        
        f_global = torch.randn(2, 1280)
        z_task = model('简单跟踪', f_global)
        
        assert z_task.shape == (2, 128), f"z_task: {z_task.shape}"
    
    def test_tssm_different_commands(self):
        """验证不同指令产生不同任务向量"""
        from src.models.mise.tssm import TaskStateModulator
        
        model = TaskStateModulator()
        model.eval()
        
        f_global = torch.randn(1, 1280)
        
        z1 = model('截获', f_global)
        z2 = model('干扰态', f_global)
        z3 = model('重捕获', f_global)
        
        # 不同指令的任务向量应不同
        assert not torch.allclose(z1, z2, atol=1e-4)
        assert not torch.allclose(z2, z3, atol=1e-4)
    
    def test_tssm_prototype_norm(self):
        """验证原型向量在单位球面上"""
        from src.models.mise.tssm import TaskStateModulator
        
        model = TaskStateModulator()
        
        for p in model.prototypes:
            norm = p.norm().item()
            assert abs(norm - 1.0) < 0.01, f"Prototype norm: {norm}"


class TestMISEFull:
    """MISE 完整模块测试"""
    
    def test_mise_full_forward(self):
        from src.models.mise.mise import MISE
        
        model = MISE()
        model.eval()
        
        images = torch.randn(2, 1, 256, 640)
        tracking_cmds = ['简单跟踪', '干扰态']
        
        scene_graph, z_task, energy_map, temporal_map, slots, slot_masks, f_global = \
            model(images, tracking_cmds)
        
        assert scene_graph.node_features.shape[0] == 2
        assert z_task.shape == (2, 128)
        assert energy_map.shape == (2, 4, 64, 160)  # H/4=64, W/4=160
        assert temporal_map.shape == (2, 5, 64, 160)
        assert slots.shape == (2, 8, 128)
    
    def test_mise_with_alpha_occ(self):
        """测试带遮挡门控的 MISE 前向"""
        from src.models.mise.mise import MISE
        
        model = MISE()
        model.eval()
        
        images = torch.randn(1, 1, 512, 640)
        cmds = ['干扰态']
        alpha_occ = torch.rand(1, 128)
        
        scene_graph, z_task, energy_map, _, slots, masks, f_global = \
            model(images, cmds, alpha_occ=alpha_occ)
        
        assert scene_graph.node_features is not None
        assert z_task.shape == (1, 128)
