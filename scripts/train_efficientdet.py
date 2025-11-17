from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# 自动添加项目根目录到 Python 路径
_project_root = Path(__file__).parent.parent.resolve()
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

import torch
from torch.utils.data import DataLoader

from src.datasets.agropest import AgroPestDataset, detection_collate_fn
from src.models.efficientdet import build_efficientdet


def main() -> None:
    parser = argparse.ArgumentParser(description="Train EfficientDet on AgroPest-12.")
    parser.add_argument(
        "--config",
        type=str,
        default="",
        help="Optional path to JSON config overriding defaults.",
    )
    parser.add_argument(
        "--data-root",
        type=str,
        default="data",
        help="Dataset root directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="experiments/efficientdet",
        help="Output directory for checkpoints.",
    )
    parser.add_argument(
        "--compound-coef",
        type=int,
        default=0,
        choices=[0, 1, 2, 3, 4, 5, 6, 7],
        help="EfficientDet compound coefficient (0-7).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="Number of training epochs.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Batch size.",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=0.001,
        help="Learning rate.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device string.",
    )

    args = parser.parse_args()

    # Dataset + DataLoader（重要：detection_collate_fn 应返回 List[Tensor], List[Dict]）
    # 需要 resize 到模型期望的尺寸
    from effdet import get_efficientdet_config
    cfg = get_efficientdet_config(f'tf_efficientdet_d{args.compound_coef}')
    target_size = cfg.image_size[0]  # 假设是正方形

    # 添加 resize 变换
    from torchvision.transforms import Compose, Resize, ToTensor
    import torchvision.transforms.functional as F

    class DetectionResize:
        def __init__(self, size):
            self.size = size

        def __call__(self, image, target):
            # Resize image
            image = F.resize(image, (self.size, self.size))
            # Scale bounding boxes
            if 'boxes' in target and target['boxes'].numel() > 0:
                orig_h, orig_w = target['orig_size']
                scale_x = self.size / orig_w
                scale_y = self.size / orig_h
                target['boxes'][:, [0, 2]] *= scale_x  # x1, x2
                target['boxes'][:, [1, 3]] *= scale_y  # y1, y2
            return image, target

    transforms = DetectionResize(target_size)

    train_dataset = AgroPestDataset(data_root=args.data_root, split="train", transforms=transforms)
    val_dataset   = AgroPestDataset(data_root=args.data_root, split="valid", transforms=transforms)

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        collate_fn=detection_collate_fn, num_workers=4,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        collate_fn=detection_collate_fn, num_workers=4,
    )

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    # 注意：num_classes 不要 +1
    model = build_efficientdet(
        num_classes=train_dataset.num_classes,
        compound_coef=args.compound_coef,
        pretrained=True,
        bench="train",
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)

    best_val = float("inf")

    print("Starting EfficientDet training...")
    for epoch in range(args.epochs):
        model.train()
        running = 0.0
        nb = 0

        from tqdm import tqdm
        for images, targets in tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs} [Train]"):
            # images: List[Tensor(C,H,W)]；targets: List[{'boxes':(N,4),'labels':(N,)}]
            # 过滤空GT样本（可选，但建议过滤，避免无标注影响稳定性）
            keep = []
            for i, t in enumerate(targets):
                b = t.get("boxes", None)
                if b is not None and b.numel() > 0 and b.shape[0] > 0:
                    keep.append(i)
            if not keep:
                continue

            # batch_size=1 时，只处理一个图像
            batch_images = images[keep[0]].unsqueeze(0).to(device)  # 添加batch维度

            # 为 effdet 准备目标：bbox 和 cls
            target = targets[keep[0]]
            batch_targets = {
                "bbox": target["boxes"].to(device).float(),
                "cls": target["labels"].to(device).long(),
            }

            optimizer.zero_grad()
            loss_dict = model(batch_images, batch_targets)   # DetBenchTrain：返回 dict 或标量
            loss = loss_dict["loss"] if isinstance(loss_dict, dict) else loss_dict
            loss.backward()
            optimizer.step()

            running += float(loss.detach().cpu())
            nb += 1

        scheduler.step()
        train_loss = running / max(1, nb)

        # 简单的 val（用 train bench 也能返回 loss；或切 bench='predict' 做推理）
        model.eval()
        with torch.no_grad():
            vloss, vb = 0.0, 0
            for images, targets in val_loader:
                keep = []
                for i, t in enumerate(targets):
                    b = t.get("boxes", None)
                    if b is not None and b.numel() > 0 and b.shape[0] > 0:
                        keep.append(i)
                if not keep:
                    continue
                # batch_size=1 时，只处理一个图像
                batch_images = images[keep[0]].unsqueeze(0).to(device)

                # 为 effdet 准备目标
                target = targets[keep[0]]
                batch_targets = {
                    "bbox": target["boxes"].to(device).float(),
                    "cls": target["labels"].to(device).long(),
                }
                loss_dict = model(batch_images, batch_targets)
                loss = loss_dict["loss"] if isinstance(loss_dict, dict) else loss_dict
                vloss += float(loss.detach().cpu())
                vb += 1
            val_loss = vloss / max(1, vb)

        print(f"Epoch {epoch+1}: train_loss={train_loss:.4f}  val_loss={val_loss:.4f}")

        # 保存最佳
        if val_loss < best_val:
            best_val = val_loss
            torch.save({
                "epoch": epoch + 1,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "config": {
                    "num_classes": train_dataset.num_classes,
                    "compound_coef": args.compound_coef,
                },
            }, Path(args.output_dir) / "efficientdet_best.pth")
            print(f"  ✓ Saved best model (val_loss: {val_loss:.4f})")


if __name__ == "__main__":
    main()

