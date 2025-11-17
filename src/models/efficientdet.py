"""EfficientDet 模型实现（基于 effdet）。"""
from __future__ import annotations
from typing import Literal

import torch
import torch.nn as nn

# pip install effdet timm  （在Katana或本地环境先装好）
from effdet import get_efficientdet_config, EfficientDet
from effdet.bench import DetBenchTrain, DetBenchPredict

def build_efficientdet(
    num_classes: int,
    *,
    compound_coef: Literal[0,1,2,3,4,5,6,7] = 0,
    pretrained: bool = True,
    bench: Literal["train", "predict"] = "train",
) -> nn.Module:
    """
    构建可训练/可推理的 EfficientDet。
    注意：num_classes 是前景类别数量（不要手动 +1 背景）。
    """
    model_name = f"tf_efficientdet_d{compound_coef}"
    cfg = get_efficientdet_config(model_name)
    cfg.num_classes = num_classes
    cfg.image_size = cfg.image_size  # 保持默认，也可以根据需要改 512/640/768 等

    net = EfficientDet(cfg, pretrained_backbone=pretrained)
    net.reset_head(num_classes=num_classes)  # 以防预训练头不匹配

    if bench == "train":
        return DetBenchTrain(net, cfg)   # 训练时会返回 loss dict
    else:
        return DetBenchPredict(net, cfg) # 推理时返回解码+NMS后的检测结果

