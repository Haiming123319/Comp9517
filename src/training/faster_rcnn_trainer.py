from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from torch.optim import SGD, AdamW, Optimizer
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau, StepLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.datasets.agropest import AgroPestDataset, detection_collate_fn
from src.evaluation.coco import evaluate_coco_map
from src.evaluation.matching import greedy_match_iou
from src.evaluation.metrics import ClassificationMetrics, compute_classification_metrics
from src.models.faster_rcnn import build_faster_rcnn


@dataclass
class TrainerConfig:
    data_root: str = "data"
    output_dir: str = "experiments/faster_rcnn"
    split_train: str = "train"
    split_val: str = "valid"
    backbone: str = "resnet50"
    pretrained: bool = True
    trainable_backbone_layers: Optional[int] = 3
    epochs: int = 25
    batch_size: int = 4
    num_workers: int = 4
    lr: float = 0.005
    weight_decay: float = 1e-4
    momentum: float = 0.9
    optimizer: str = "sgd"  # ["sgd", "adamw"]
    scheduler: str = "step"  # ["step", "cosine", "plateau", "none"]
    step_size: int = 8
    gamma: float = 0.1
    device: str = "cuda"
    amp: bool = True
    patience: int = 10
    classification_iou: float = 0.5
    save_every: int = 5
    gradient_accumulation_steps: int = 1  # 梯度累积步数，用于低显存环境


class FasterRCNNTrainer:
    def __init__(self, cfg: TrainerConfig) -> None:
        self.cfg = cfg
        self.device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
        self.output_dir = Path(cfg.output_dir)
        # 确保输出目录在初始化时就创建
        self.output_dir.mkdir(parents=True, exist_ok=True)
        print(f"Output directory: {self.output_dir.absolute()}")

        self.train_dataset = AgroPestDataset(data_root=cfg.data_root, split=cfg.split_train, transforms=None)
        self.val_dataset = AgroPestDataset(data_root=cfg.data_root, split=cfg.split_val, transforms=None)

        self.model = build_faster_rcnn(
            num_classes=self.train_dataset.num_classes,
            backbone=cfg.backbone,  # type: ignore[arg-type]
            pretrained=cfg.pretrained,
            trainable_backbone_layers=cfg.trainable_backbone_layers,
        )
        self.model.to(self.device)

        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=cfg.batch_size,
            shuffle=True,
            num_workers=cfg.num_workers,
            collate_fn=detection_collate_fn,
        )
        self.val_loader = DataLoader(
            self.val_dataset,
            batch_size=cfg.batch_size,
            shuffle=False,
            num_workers=cfg.num_workers,
            collate_fn=detection_collate_fn,
        )

        self.optimizer = self._build_optimizer()
        self.scheduler = self._build_scheduler()
        # 使用新的 torch.amp API 替代已弃用的 torch.cuda.amp
        self.scaler = torch.amp.GradScaler("cuda", enabled=cfg.amp) if cfg.amp else None

    def _build_optimizer(self) -> Optimizer:
        params = [p for p in self.model.parameters() if p.requires_grad]
        if self.cfg.optimizer.lower() == "sgd":
            return SGD(params, lr=self.cfg.lr, momentum=self.cfg.momentum, weight_decay=self.cfg.weight_decay)
        if self.cfg.optimizer.lower() == "adamw":
            return AdamW(params, lr=self.cfg.lr, weight_decay=self.cfg.weight_decay)
        raise ValueError(f"Unsupported optimizer: {self.cfg.optimizer}")

    def _build_scheduler(self):
        if self.cfg.scheduler == "none":
            return None
        if self.cfg.scheduler == "step":
            return StepLR(self.optimizer, step_size=self.cfg.step_size, gamma=self.cfg.gamma)
        if self.cfg.scheduler == "cosine":
            return CosineAnnealingLR(self.optimizer, T_max=self.cfg.epochs)
        if self.cfg.scheduler == "plateau":
            return ReduceLROnPlateau(self.optimizer, mode="max", patience=3, factor=0.5, verbose=True)
        raise ValueError(f"Unsupported scheduler: {self.cfg.scheduler}")

    def _move_targets_to_device(self, targets: List[Dict]) -> List[Dict]:
        new_targets = []
        for target in targets:
            new_target = {}
            for key, value in target.items():
                if torch.is_tensor(value):
                    new_target[key] = value.to(self.device)
                else:
                    new_target[key] = value
            new_targets.append(new_target)
        return new_targets

    def _train_one_epoch(self, epoch: int) -> float:
        self.model.train()
        running_loss = 0.0
        batches_processed = 0  # 实际处理的批次数量（排除空标注）
        accumulation_steps = self.cfg.gradient_accumulation_steps

        progress = tqdm(self.train_loader, desc=f"Epoch {epoch+1}/{self.cfg.epochs}", unit="batch")
        self.optimizer.zero_grad()  # 在 epoch 开始时清零梯度
        
        for batch_idx, (images, targets) in enumerate(progress):
            # 过滤掉空标注的样本（没有标注框的图像）
            # Faster R-CNN 在训练时要求每个样本至少有一个标注框
            filtered_images = []
            filtered_targets = []
            for img, tgt in zip(images, targets):
                # 检查是否有标注框（boxes 不为空）
                if tgt["boxes"].numel() > 0 and tgt["boxes"].shape[0] > 0:
                    filtered_images.append(img)
                    filtered_targets.append(tgt)
            
            # 如果批次中所有样本都是空标注，跳过这个批次
            if not filtered_images:
                continue
            
            # 将过滤后的数据移到设备上
            filtered_images = [img.to(self.device) for img in filtered_images]
            filtered_targets = self._move_targets_to_device(filtered_targets)

            # 使用新的 torch.amp API 替代已弃用的 torch.cuda.amp
            with torch.amp.autocast("cuda", enabled=self.cfg.amp):
                loss_dict = self.model(filtered_images, filtered_targets)
                losses = sum(loss for loss in loss_dict.values())
                # 梯度累积：除以累积步数
                losses = losses / accumulation_steps

            # 反向传播
            if self.scaler is not None:
                self.scaler.scale(losses).backward()
            else:
                losses.backward()

            # 梯度累积：每 accumulation_steps 步更新一次
            if (batch_idx + 1) % accumulation_steps == 0:
                if self.scaler is not None:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    self.optimizer.step()
                self.optimizer.zero_grad()

            loss_value = losses.item() * accumulation_steps  # 恢复原始损失值用于显示
            running_loss += loss_value
            batches_processed += 1
            progress.set_postfix({"loss": f"{loss_value:.4f}"})

        # 处理剩余的梯度（如果最后一批不是 accumulation_steps 的倍数）
        if batches_processed % accumulation_steps != 0:
            if self.scaler is not None:
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                self.optimizer.step()
            self.optimizer.zero_grad()

        avg_loss = running_loss / max(1, batches_processed)
        return avg_loss

    def _evaluate_classification(self) -> ClassificationMetrics:
        self.model.eval()
        y_true: List[int] = []
        y_pred: List[int] = []
        y_prob: List[List[float]] = []

        with torch.no_grad():
            for images, targets in self.val_loader:
                images = [img.to(self.device) for img in images]
                outputs = self.model(images)

                for target, output in zip(targets, outputs):
                    gt_boxes = target["boxes"].to(self.device)
                    pred_boxes = output["boxes"].to(self.device)
                    match_pairs = greedy_match_iou(gt_boxes, pred_boxes, iou_threshold=self.cfg.classification_iou)

                    for gt_idx, pred_idx in match_pairs:
                        gt_label = int(target["labels"][gt_idx])
                        pred_label = int(output["labels"][pred_idx].item())
                        score_vec = [0.0] * self.train_dataset.num_classes
                        score_vec[pred_label] = float(output["scores"][pred_idx].item())
                        y_true.append(gt_label)
                        y_pred.append(pred_label)
                        y_prob.append(score_vec)

        if not y_true:
            return ClassificationMetrics(precision=0.0, recall=0.0, f1=0.0, accuracy=0.0, auc=None)
        return compute_classification_metrics(y_true=y_true, y_pred=y_pred, y_prob=y_prob, average="macro")

    def _evaluate_detection(self) -> Dict[str, float]:
        return evaluate_coco_map(self.model, self.val_loader, device=self.device)

    def train(self) -> Dict[str, float]:
        # 确保输出目录存在
        self.output_dir.mkdir(parents=True, exist_ok=True)
        print(f"Training started. Output directory: {self.output_dir.absolute()}")
        
        best_map = -math.inf
        epochs_without_improvement = 0
        history: List[Dict[str, float]] = []

        try:
            for epoch in range(self.cfg.epochs):
                epoch_start = time.time()
                train_loss = self._train_one_epoch(epoch)

                detection_metrics = self._evaluate_detection()
                classification_metrics = self._evaluate_classification()

                epoch_time = time.time() - epoch_start

                metrics_record = {
                    "epoch": epoch + 1,
                    "train_loss": float(train_loss),
                    "time_sec": float(epoch_time),
                    **{f"detection_{k}": v for k, v in detection_metrics.items()},
                    **{f"classification_{k}": v for k, v in classification_metrics.to_dict().items()},
                }
                history.append(metrics_record)
                self._log_metrics(metrics_record)

                current_map = detection_metrics.get("mAP", float("-inf"))
                if current_map > best_map:
                    best_map = current_map
                    epochs_without_improvement = 0
                    self._save_checkpoint(epoch, best=True)
                else:
                    epochs_without_improvement += 1

                if self.scheduler is not None:
                    if isinstance(self.scheduler, ReduceLROnPlateau):
                        self.scheduler.step(current_map)
                    else:
                        self.scheduler.step()

                if epochs_without_improvement >= self.cfg.patience:
                    print(f"Early stopping triggered at epoch {epoch+1}")
                    break

                if (epoch + 1) % self.cfg.save_every == 0:
                    self._save_checkpoint(epoch, best=False)

        except KeyboardInterrupt:
            print("\nTraining interrupted by user. Saving current state...")
            self._save_checkpoint(epoch if 'epoch' in locals() else 0, best=False)
        except Exception as e:
            print(f"\nError during training: {e}")
            import traceback
            traceback.print_exc()
            # 尝试保存当前状态
            try:
                self._save_checkpoint(epoch if 'epoch' in locals() else 0, best=False)
            except:
                pass
            raise

        history_path = self.output_dir / "training_history.json"
        with history_path.open("w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)
        
        print(f"\n✓ Training complete. Results saved to {self.output_dir.absolute()}")
        
        # 自动生成训练可视化
        try:
            print("\nGenerating training visualizations...")
            from scripts.generate_training_plots import plot_training_history
            figures_dir = self.output_dir / "figures"
            figures_dir.mkdir(exist_ok=True)
            plot_training_history(history_path, figures_dir)
        except Exception as e:
            print(f"Warning: Failed to generate training plots: {e}")

        return history[-1] if history else {}

    def _save_checkpoint(self, epoch: int, *, best: bool) -> None:
        # 确保输出目录存在
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        state = {
            "epoch": epoch + 1,
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "config": asdict(self.cfg),
        }
        # 只有在使用 AMP 时才保存 scaler 状态
        if self.scaler is not None:
            state["scaler_state"] = self.scaler.state_dict()
        suffix = "best" if best else f"epoch{epoch+1}"
        ckpt_path = self.output_dir / f"faster_rcnn_{suffix}.pth"
        
        try:
            torch.save(state, ckpt_path)
            print(f"✓ Checkpoint saved: {ckpt_path}")
        except Exception as e:
            print(f"✗ Error saving checkpoint: {e}")
            raise

    def _log_metrics(self, metrics_record: Dict[str, float]) -> None:
        log_path = self.output_dir / "metrics.log"
        line = json.dumps(metrics_record)
        # 使用追加模式，但添加文件锁以避免并发写入冲突
        import fcntl
        try:
            with log_path.open("a", encoding="utf-8") as f:
                fcntl.flock(f.fileno(), fcntl.LOCK_EX)  # 获取排他锁
                f.write(line + "\n")
                f.flush()  # 确保立即写入
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)  # 释放锁
        except (ImportError, OSError):
            # 如果 fcntl 不可用（如 Windows），回退到普通写入
            # 或者如果文件锁失败，仍然尝试写入
            with log_path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")
                f.flush()
