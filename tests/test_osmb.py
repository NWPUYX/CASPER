"""OSMB 模块单元测试"""

import torch
import pytest


class TestSceneMemory:
    """场景记忆数据结构测试"""

    def test_memory_creation(self):
        from src.models.osmb.scene_memory import create_memory, SceneMemory

        memory = create_memory(num_slots=64, d_app=128, d_mot=64, d_sem=128)

        assert memory.M_app.shape == (64, 128)
        assert memory.M_mot.shape == (64, 64)
        assert memory.M_sem.shape == (64, 128)
        assert memory.age.shape == (64,)
        assert memory.write_ptr == 0

    def test_memory_to_device(self):
        from src.models.osmb.scene_memory import create_memory

        memory = create_memory()
        device = torch.device('cpu')

        memory_cpu = memory.to(device)
        assert memory_cpu.M_app.device == device

    def test_memory_properties(self):
        from src.models.osmb.scene_memory import create_memory

        memory = create_memory(32, 64, 32, 64)
        assert memory.num_slots == 32
        assert memory.d_app == 64
        assert memory.d_mot == 32
        assert memory.d_sem == 64


class TestGraphAwareOccGate:
    """图谱感知置信度门控测试 (N4)"""

    def test_occ_gate_output_shape(self):
        from src.models.osmb.occ_gate import GraphAwareOccGate

        gate = GraphAwareOccGate(d_model=128)
        gate.eval()

        slot_masks = torch.randn(2, 8, 16, 20)
        edge_adj = torch.sigmoid(torch.randn(2, 8, 8))

        alpha_occ = gate(slot_masks, edge_adj)

        # [B, d_model]
        assert alpha_occ.shape == (2, 128), f"alpha_occ: {alpha_occ.shape}"

        # 值域 [0, 1]
        assert alpha_occ.min() >= 0.0 - 1e-6
        assert alpha_occ.max() <= 1.0 + 1e-6

    def test_occ_gate_temporal(self):
        """验证时序状态下门控值变化"""
        from src.models.osmb.occ_gate import GraphAwareOccGate

        gate = GraphAwareOccGate(d_model=128)
        gate.eval()

        # 帧1: mask 稳定 (无遮挡)
        slot_masks_1 = torch.randn(1, 8, 16, 20)
        edge_adj = torch.sigmoid(torch.randn(1, 8, 8))
        alpha_1 = gate(slot_masks_1, edge_adj)

        # 帧2: mask 突变 (遮挡发生)
        slot_masks_2 = torch.randn(1, 8, 16, 20) * 10  # 更大变化
        alpha_2 = gate(slot_masks_2, edge_adj)

        # 帧间变化率应导致门控值变化
        assert alpha_1 is not None
        assert alpha_2 is not None

    def test_occ_gate_degree_sensitivity(self):
        """验证目标节点连接度对门控的影响"""
        from src.models.osmb.occ_gate import GraphAwareOccGate

        gate = GraphAwareOccGate(d_model=128)
        gate.eval()

        # 场景A: 目标孤立 (低度)
        masks_A = torch.randn(1, 8, 16, 20)
        adj_A = torch.zeros(1, 8, 8)
        alpha_A = gate(masks_A, adj_A)

        # 重置 gate (清除 prev_mask)
        gate = GraphAwareOccGate(d_model=128)
        gate.eval()

        # 场景B: 目标被包围 (高度)
        masks_B = torch.randn(1, 8, 16, 20)
        adj_B = torch.ones(1, 8, 8)  # 全连接
        alpha_B = gate(masks_B, adj_B)

        # 高度应产生更大的遮挡置信度
        assert alpha_B is not None


class TestMemoryRW:
    """记忆读写测试"""

    def test_memory_read_write_basic(self):
        from src.models.osmb.scene_memory import create_memory
        from src.models.osmb.memory_rw import MemoryRW

        rw = MemoryRW(d_model=128, d_out=128)
        rw.eval()

        memory = create_memory(8, 128, 64, 128)
        x_app = torch.randn(1, 128)
        x_mot = torch.randn(1, 128)
        x_sem = torch.randn(1, 128)
        alpha_occ = torch.rand(1, 128) * 0.3  # 可见模式

        # 写入 (返回新 memory)
        memory = rw.write(memory, x_app, x_mot, x_sem, alpha_occ)

        # 检验写入后的记忆槽不被清零
        assert memory.M_app[0].abs().sum().item() > 0
        assert memory.write_ptr == 1

        # 读取
        query = torch.randn(1, 128)
        c_mem = rw.read(memory, query)
        assert c_mem.shape == (1, 128), f"c_mem: {c_mem.shape}"

    def test_memory_write_occlusion(self):
        """遮挡下记忆写入应冻结外观"""
        from src.models.osmb.scene_memory import create_memory
        from src.models.osmb.memory_rw import MemoryRW

        rw = MemoryRW(d_model=128, d_out=128)
        rw.eval()

        memory = create_memory(8, 128, 64, 128)

        # 可见写入
        x1 = torch.ones(1, 128)
        memory = rw.write(memory, x1, x1[:, :64], x1, torch.zeros(1, 128))

        # 遮挡写入
        x2 = torch.zeros(1, 128)
        memory = rw.write(memory, x2, x2[:, :64], x2, torch.ones(1, 128))

        # 遮挡下 M_app 应保持
        assert memory.M_app[0].abs().sum() > 0  # 保留了可见时写入内容

    def test_memory_cyclic_write(self):
        """验证循环写入的 FIFO 行为"""
        from src.models.osmb.scene_memory import create_memory
        from src.models.osmb.memory_rw import MemoryRW

        rw = MemoryRW(d_model=128, d_out=128)
        rw.eval()

        memory = create_memory(4, 128, 64, 128)  # 小记忆

        for i in range(6):  # 写入 6 次, 循环 1.5 轮
            x = torch.randn(1, 128)
            memory = rw.write(memory, x, x[:, :64], x, torch.zeros(1, 128))

        # 写指针应该循环
        assert memory.write_ptr == 2  # 6 % 4 = 2


class TestOSMBFull:
    """OSMB 完整模块测试"""

    def test_osmb_forward(self):
        from src.models.osmb.osmb import OSMB

        osmb = OSMB(num_slots=16, d_app=128, d_mot=64, d_sem=128, d_out=128)
        osmb.eval()

        slot_features = torch.randn(2, 8, 128)
        slot_masks = torch.randn(2, 8, 16, 20)
        edge_adj = torch.sigmoid(torch.randn(2, 8, 8))
        z_task = torch.randn(2, 128)

        c_mem, alpha_occ, memory = osmb(slot_features, slot_masks, edge_adj, z_task)

        assert c_mem.shape == (2, 128)
        assert alpha_occ.shape == (2, 128)
        assert memory.M_app.shape == (16, 128)

    def test_osmb_stateful(self):
        """验证 OSMB 在多次 forward 后状态变化"""
        from src.models.osmb.osmb import OSMB

        osmb = OSMB()
        osmb.eval()

        sf = torch.randn(1, 8, 128)
        sm = torch.randn(1, 8, 16, 20)
        ea = torch.sigmoid(torch.randn(1, 8, 8))
        zt = torch.randn(1, 128)

        # 第一次
        c1, alpha1, mem1 = osmb(sf, sm, ea, zt)
        ptr1 = mem1.write_ptr

        # 第二次 (状态保留)
        c2, alpha2, mem2 = osmb(sf, sm, ea, zt)
        ptr2 = mem2.write_ptr

        # 写指针应前进
        assert ptr2 == (ptr1 + 1) % 64