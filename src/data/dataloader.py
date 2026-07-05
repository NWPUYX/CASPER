"""DataLoader 工厂函数"""

import torch
from torch.utils.data import DataLoader, random_split
from src.data.dataset import IRSequenceDataset
from src.data.collate import sequence_collate


def create_dataloaders(
    train_path: str,
    val_path: str = None,
    batch_size: int = 32,
    sequence_length: int = 32,
    stride: int = 8,
    augment: bool = True,
    load_semantics: bool = False,
    val_split: float = 0.1,
    num_workers: int = 4,
) -> tuple:
    """创建训练和验证 DataLoader"""
    
    # 训练集
    train_dataset = IRSequenceDataset(
        data_dir=train_path,
        sequence_length=sequence_length,
        stride=stride,
        augment=augment,
        load_semantics=load_semantics,
    )
    
    # 验证集
    if val_path:
        val_dataset = IRSequenceDataset(
            data_dir=val_path,
            sequence_length=sequence_length,
            stride=stride * 2,  # 验证集更稀疏
            augment=False,
            load_semantics=load_semantics,
        )
    else:
        # 从训练集划分
        val_size = int(len(train_dataset) * val_split)
        train_size = len(train_dataset) - val_size
        train_dataset, val_dataset = random_split(
            train_dataset, [train_size, val_size]
        )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=sequence_collate,
        pin_memory=True,
        drop_last=True,
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=sequence_collate,
        pin_memory=True,
    )
    
    return train_loader, val_loader


def create_inference_loader(
    data_path: str,
    sequence_length: int = 64,
    batch_size: int = 1,
) -> DataLoader:
    """创建推理 DataLoader (单序列, 无增强)"""
    dataset = IRSequenceDataset(
        data_dir=data_path,
        sequence_length=sequence_length,
        stride=sequence_length,  # 无重叠
        augment=False,
        load_semantics=False,
    )
    
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        collate_fn=sequence_collate,
    )
