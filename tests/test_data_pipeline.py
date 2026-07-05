"""数据管线单元测试"""

import torch
import pytest
import tempfile
import os
import json


class TestFormats:
    """数据格式定义测试"""
    
    def test_scene_graph(self):
        from src.data.formats import SceneGraph
        
        sg = SceneGraph(
            node_features=torch.randn(6, 64),
            edge_adj=torch.sigmoid(torch.randn(6, 6)),
            edge_types=torch.randn(5, 4),
            type_probs=torch.randn(5, 4),
            slot_masks=torch.randn(6, 16, 20),
            topology_semantics=torch.zeros(6, dtype=torch.long),
        )
        
        # to device
        sg_cpu = sg.to('cpu')
        assert sg_cpu.node_features.device.type == 'cpu'
        
        # 属性存在
        assert hasattr(sg, 'node_features')
        assert hasattr(sg, 'edge_adj')
    
    def test_sequence_data(self):
        from src.data.formats import SequenceData
        
        seq = SequenceData(
            frames=torch.randn(2, 16, 1, 128, 160),
            timestamps=torch.randn(2, 16),
            tracking_cmds=[['简单跟踪'] * 16, ['干扰态'] * 16],
            lengths=torch.tensor([16, 16]),
        )
        
        assert seq.frames.shape == (2, 16, 1, 128, 160)
        assert seq.device.type == 'cpu'
        
        # to device
        seq_cpu = seq.to('cpu')
        assert seq_cpu.frames.device.type == 'cpu'


class TestTransforms:
    """数据增强测试"""
    
    def test_augmentation_pipeline(self):
        from src.data.transforms import get_default_augmentation
        
        transforms = get_default_augmentation(augment=True)
        image = torch.randn(1, 128, 160)
        
        transformed = transforms(image)
        
        assert transformed.shape == (1, 128, 160), f"shape: {transformed.shape}"
        assert not torch.isnan(transformed).any()
    
    def test_no_augmentation(self):
        from src.data.transforms import get_default_augmentation
        
        transforms = get_default_augmentation(augment=False)
        image = torch.randn(1, 128, 160)
        
        result = transforms(image)
        assert torch.allclose(result, image)  # 不变
    
    def test_brightness_contrast(self):
        from src.data.transforms import RandomBrightnessContrast
        
        t = RandomBrightnessContrast(p=1.0)
        image = torch.ones(1, 64, 64) * 0.5
        
        result = t(image)
        assert result.shape == (1, 64, 64)
        assert (result >= 0).all() and (result <= 1).all()
    
    def test_noise(self):
        from src.data.transforms import RandomNoise
        
        t = RandomNoise(noise_std=0.1, p=1.0)
        image = torch.ones(1, 64, 64) * 0.5
        
        result = t(image)
        assert result.shape == (1, 64, 64)
    
    def test_blur(self):
        from src.data.transforms import RandomBlur
        
        t = RandomBlur(p=1.0)
        image = torch.zeros(1, 32, 32)
        image[:, 16, 16] = 1.0
        
        result = t(image)
        assert result.shape == (1, 32, 32)
    
    def test_crop(self):
        from src.data.transforms import RandomCrop
        
        t = RandomCrop(p=1.0)
        image = torch.randn(1, 128, 160)
        
        result = t(image)
        assert result.shape == (1, 128, 160)


class TestCollate:
    """批次 collate 测试"""
    
    def test_sequence_collate_no_gt(self):
        from src.data.formats import SequenceData
        from src.data.collate import sequence_collate
        
        seq1 = SequenceData(
            frames=torch.randn(1, 10, 1, 64, 64),
            timestamps=torch.arange(10, dtype=torch.float32).unsqueeze(0),
            tracking_cmds=[['简单跟踪'] * 10],
            lengths=torch.tensor([10]),
        )
        
        seq2 = SequenceData(
            frames=torch.randn(1, 7, 1, 64, 64),
            timestamps=torch.arange(7, dtype=torch.float32).unsqueeze(0),
            tracking_cmds=[['干扰态'] * 7],
            lengths=torch.tensor([7]),
        )
        
        batch = sequence_collate([seq1, seq2])
        
        # 应该填充到 max length=10
        assert batch.frames.shape == (2, 10, 1, 64, 64), f"frames: {batch.frames.shape}"
        assert batch.timestamps.shape == (2, 10)
        assert batch.lengths.tolist() == [10, 7]


class TestDataset:
    """Dataset 测试 (使用临时文件)"""
    
    def test_dataset_creation(self):
        from src.data.dataset import IRSequenceDataset
        
        # 创建临时元数据文件
        with tempfile.TemporaryDirectory() as tmpdir:
            images_dir = os.path.join(tmpdir, 'images')
            os.makedirs(images_dir)
            
            # 创建假的元数据
            meta_path = os.path.join(tmpdir, 'metadata.jsonl')
            with open(meta_path, 'w') as f:
                for i in range(5):
                    entry = {
                        'sequence_id': 'test_seq',
                        'frame_id': i,
                        'image_path': f'images/frame_{i:04d}.png',
                        'timestamp': i * 0.02,
                        'target': {
                            'visible': True,
                            'bbox': [100, 100, 120, 130],
                            'velocity': [5, -3],
                        },
                        'decoys': [],
                        'occlusion': {'active': False, 'source_id': None, 'ratio': 0.0},
                        'tracking_cmd': '简单跟踪',
                    }
                    f.write(json.dumps(entry) + '\n')
            
            # 创建假图 (纯黑)
            from PIL import Image
            import numpy as np
            for i in range(5):
                img = np.zeros((256, 256), dtype=np.uint8)
                Image.fromarray(img).save(os.path.join(images_dir, f'frame_{i:04d}.png'))
            
            dataset = IRSequenceDataset(
                data_dir=tmpdir,
                sequence_length=3,
                stride=1,
                load_semantics=False,
            )
            
            assert len(dataset) >= 1
            sample = dataset[0]
            assert sample.frames.shape[-2:] == (256, 256)
    
    def test_load_image(self):
        from src.data.dataset import load_image
        
        with tempfile.TemporaryDirectory() as tmpdir:
            from PIL import Image
            import numpy as np
            
            path = os.path.join(tmpdir, 'test.png')
            img = (np.random.rand(128, 160) * 255).astype(np.uint8)
            Image.fromarray(img).save(path)
            
            tensor = load_image(path)
            
            assert tensor.shape == (1, 128, 160)
            assert tensor.dtype == torch.float32
            assert tensor.min() >= 0.0
            assert tensor.max() <= 1.0
