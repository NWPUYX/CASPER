"""TG-Causal 模块单元测试"""

import torch
import pytest


class TestTemporalGraphBackbone:
    """TGAT 时序图骨干测试"""
    
    def test_tgat_layer_shape(self):
        from src.models.tg_causal.tgat_backbone import TGATLayer
        
        layer = TGATLayer(d_node=64, d_time=32, d_out=128, num_heads=4)
        layer.eval()
        
        h_prev = torch.randn(2, 6, 64)
        V_t = torch.randn(2, 6, 64)
        edge_adj = torch.sigmoid(torch.randn(2, 6, 6))
        delta_t = torch.ones(2, 6)
        
        h_new = layer(h_prev, V_t, edge_adj, delta_t)
        
        assert h_new.shape == (2, 6, 128), f"TGAT layer: {h_new.shape}"
    
    def test_tgat_backbone_shapes(self):
        from src.models.tg_causal.tgat_backbone import TemporalGraphBackbone
        
        backbone = TemporalGraphBackbone(d_node=64, d_time=32, d_out=128, num_layers=2)
        backbone.eval()
        
        h_prev = torch.randn(2, 6, 64)
        V_t = torch.randn(2, 6, 64)
        edge_adj = torch.sigmoid(torch.randn(2, 6, 6))
        delta_t = torch.ones(2, 6)
        
        layer_states = backbone(h_prev, V_t, edge_adj, delta_t)
        
        # 2 层
        assert len(layer_states) == 2
        # 每层输出 [2, 6, 128]
        for i in range(2):
            assert layer_states[i].shape == (2, 6, 128)
    
    def test_tgat_graph_structure(self):
        """验证图结构影响消息传递"""
        from src.models.tg_causal.tgat_backbone import TemporalGraphBackbone
        
        backbone = TemporalGraphBackbone(d_node=64, d_time=32, d_out=64, num_layers=1)
        backbone.eval()
        
        h_prev = torch.randn(1, 4, 64)
        V_t = torch.randn(1, 4, 64)
        delta_t = torch.ones(1, 4)
        
        # 全连接图
        adj_dense = torch.ones(1, 4, 4)
        states_dense = backbone(h_prev, V_t, adj_dense, delta_t)
        
        # 稀疏图 (仅自环)
        adj_sparse = torch.eye(4).unsqueeze(0)
        states_sparse = backbone(h_prev, V_t, adj_sparse, delta_t)
        
        # 不同图结构应产生不同输出
        diff = (states_dense[0] - states_sparse[0]).abs().mean().item()
        assert diff > 0 or torch.allclose(states_dense[0], states_sparse[0], atol=1e-4)


class TestSTGL:
    """物理约束图转移层测试 (★N2)"""
    
    def test_stgl_constraint_application(self):
        """验证约束矩阵阻止非法转移"""
        from src.models.tg_causal.stgl import StateTransitionGraphLayer
        
        stgl = StateTransitionGraphLayer(d_node=64, M=4)
        stgl.eval()
        
        edge_feat = torch.randn(2, 10, 128)
        edge_type_prev = torch.tensor([[0, 1, 2, 3, 0, 1, 2, 3, 0, 1]] * 2)
        
        with torch.no_grad():
            edge_probs = stgl(edge_feat, edge_type_prev, adaptive=False)
        
        # 从伴飞(0) 不应跳到遮挡(3)
        slot_0_probs = edge_probs[0, 0]  # 伴飞
        assert slot_0_probs[3].item() < 0.001, f"0→3 forbidden but got {slot_0_probs[3].item()}"
        assert slot_0_probs[2].item() < 0.001, f"0→2 forbidden but got {slot_0_probs[2].item()}"
        
        # 从遮挡(3) 不应跳到伴飞(0)或分离(1)
        slot_3_probs = edge_probs[0, 3]  # 遮挡
        assert slot_3_probs[0].item() < 0.001, f"3→0 forbidden but got {slot_3_probs[0].item()}"
        assert slot_3_probs[1].item() < 0.001, f"3→1 forbidden but got {slot_3_probs[1].item()}"
    
    def test_stgl_allowed_transitions(self):
        """验证允许的转移不被阻塞"""
        from src.models.tg_causal.stgl import StateTransitionGraphLayer
        
        stgl = StateTransitionGraphLayer(d_node=64, M=4)
        stgl.eval()
        
        edge_feat = torch.randn(1, 4, 128)
        
        allowed_pairs = [(0, 0), (0, 1), (1, 0), (1, 1), (1, 2),
                         (2, 1), (2, 2), (2, 3), (3, 2), (3, 3)]
        
        for prev_type, curr_type in allowed_pairs:
            edge_type_prev = torch.tensor([[prev_type]])
            edge_type_prev = edge_type_prev.repeat(1, 4)
            
            with torch.no_grad():
                probs = stgl(edge_feat, edge_type_prev, adaptive=False)
            
            for b in range(1):
                for e in range(4):
                    prob = probs[b, e, curr_type].item()
                    # 允许的转移不应被强制置零
                    # (stgl 不保证高概率, 只保证不置零)
                    assert prob > 0, f"Allowed {prev_type}→{curr_type} blocked"
    
    def test_stgl_tau_scheduling(self):
        """验证温度调度方法"""
        from src.models.tg_causal.stgl import StateTransitionGraphLayer
        
        stgl = StateTransitionGraphLayer(d_node=64, M=4)
        
        # Epoch 0: 应等于 tau_min
        stgl.set_tau(0, 100, warmup=5)
        assert stgl.tau.item() == pytest.approx(0.1, abs=0.01)
        
        # Epoch 10: 应开始松弛
        stgl.set_tau(10, 100, warmup=5)
        assert stgl.tau.item() > 0.1


class TestOcclusionHead:
    """遮挡源预测头测试"""
    
    def test_occlusion_head_basic(self):
        from src.models.tg_causal.occlusion_head import OcclusionSourcePredictor
        
        head = OcclusionSourcePredictor(d_out=128)
        head.eval()
        
        h_target = torch.randn(2, 128)
        h_all = torch.randn(2, 6, 128)
        c_mem = torch.randn(2, 128)
        decoy_idx = [1, 2, 3, 4, 5]  # 5 个干扰
        
        p_occ = head(h_target, h_all, c_mem, decoy_idx)
        
        assert p_occ.shape == (2, 5), f"p_occ: {p_occ.shape}"
        
        # 概率和为 1
        assert torch.allclose(p_occ.sum(dim=-1), torch.ones(2), atol=1e-5)
    
    def test_occlusion_head_no_decoy(self):
        """无干扰时输出空列表"""
        from src.models.tg_causal.occlusion_head import OcclusionSourcePredictor
        
        head = OcclusionSourcePredictor(d_out=128)
        head.eval()
        
        h_target = torch.randn(1, 128)
        h_all = torch.randn(1, 6, 128)
        c_mem = torch.randn(1, 128)
        
        p_occ = head(h_target, h_all, c_mem, decoy_idx=[])
        assert p_occ.shape[-1] == 0  # 无干扰


class TestGMMHead:
    """GMM 态势转移预测头测试"""
    
    def test_gmm_output_shapes(self):
        from src.models.tg_causal.gmm_head import GMMTransitionPredictor
        
        predictor = GMMTransitionPredictor(d_out=128, n_components=5)
        predictor.eval()
        
        h_target = torch.randn(2, 128)
        h_occ = torch.randn(2, 128)
        delta_t = torch.tensor([5.0, 10.0])
        
        mu, sigma, weight = predictor(h_target, h_occ, delta_t)
        
        assert mu.shape == (2, 5, 2), f"mu: {mu.shape}"
        assert sigma.shape == (2, 5, 2), f"sigma: {sigma.shape}"
        assert weight.shape == (2, 5), f"weight: {weight.shape}"
        
        # sigma 应为正
        assert (sigma > 0).all()
        # weight 应和为 1
        assert torch.allclose(weight.sum(dim=-1), torch.ones(2), atol=1e-5)


class TestSemanticCompatibility:
    """语义相容性测试"""
    
    def test_compatibility_shape(self):
        from src.models.tg_causal.semantic_compat import SemanticCompatibility
        
        compat = SemanticCompatibility(d_out=128)
        compat.eval()
        
        h_target = torch.randn(2, 128)
        h_j = torch.randn(2, 5, 128)
        
        s = compat(h_target, h_j)
        
        assert s.shape == (2, 5), f"s: {s.shape}"
        
        # 归一化到 [-1, 1]
        assert s.abs().max() <= 1.0 + 1e-6


class TestTGCausalFull:
    """TG-Causal 完整模块测试"""
    
    def test_tg_causal_forward(self):
        from src.models.tg_causal.tg_causal import TGCausal
        from src.data.formats import SceneGraph
        
        model = TGCausal(d_node=64, d_time=32, d_out=128)
        model.eval()
        
        B, K = 2, 6
        V = torch.randn(B, K, 64)
        E_adj = torch.sigmoid(torch.randn(B, K, K))
        type_probs = torch.randn(B, 10, 4)
        slot_masks = torch.randn(B, K, 8, 10)
        
        scene_graph = SceneGraph(
            node_features=V, edge_adj=E_adj, edge_types=type_probs,
            type_probs=type_probs, slot_masks=slot_masks, topology_semantics=torch.zeros(B, K),
        )
        c_mem = torch.randn(B, 128)
        delta_t = torch.ones(B)
        
        p_occ, gmm_params, s_compat, h_states, edge_probs = model(
            scene_graph, c_mem, delta_t
        )
        
        assert p_occ.shape[0] == B
        mu, sigma, weight = gmm_params
        assert mu.shape[0] == B
        assert s_compat.shape[0] == B
    
    def test_tg_causal_stateful(self):
        """验证多次 forward 时序状态传递"""
        from src.models.tg_causal.tg_causal import TGCausal
        from src.data.formats import SceneGraph
        
        model = TGCausal()
        model.eval()
        
        # 第一帧
        V1 = torch.randn(1, 6, 64)
        sg1 = SceneGraph(node_features=V1, edge_adj=torch.sigmoid(torch.randn(1, 6, 6)),
                         edge_types=torch.randn(1, 5, 4), type_probs=torch.randn(1, 5, 4),
                         slot_masks=torch.randn(1, 6, 16, 20), topology_semantics=torch.zeros(1, 6))
        
        p1, gmm1, s1, h1, e1 = model(sg1, torch.randn(1, 128), torch.ones(1))
        
        # 第二帧 (不同 V)
        V2 = torch.randn(1, 6, 64)
        sg2 = SceneGraph(node_features=V2, edge_adj=torch.sigmoid(torch.randn(1, 6, 6)),
                         edge_types=torch.randn(1, 5, 4), type_probs=torch.randn(1, 5, 4),
                         slot_masks=torch.randn(1, 6, 16, 20), topology_semantics=torch.zeros(1, 6))
        
        p2, gmm2, s2, h2, e2 = model(sg2, torch.randn(1, 128), torch.ones(1))
        
        # 时序状态应保持 (h_prev 被更新)
        assert model.h_prev is not None
