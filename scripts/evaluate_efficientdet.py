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
from src.evaluation.matching import greedy_match_iou
from src.models.efficientdet import build_efficientdet


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate EfficientDet model.")
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to EfficientDet checkpoint.",
    )
    parser.add_argument(
        "--data-root",
        type=str,
        default="data",
        help="Dataset root directory.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["train", "valid", "test"],
        help="Dataset split to evaluate.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Batch size.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device string.",
    )
    parser.add_argument(
        "--iou-threshold",
        type=float,
        default=0.5,
        help="IoU threshold for classification metrics.",
    )
    parser.add_argument(
        "--save-json",
        type=str,
        default="",
        help="Optional path to save metrics JSON.",
    )

    args = parser.parse_args()

    # 加载检查点
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    config = checkpoint.get("config", {})

    # 创建数据集
    dataset = AgroPestDataset(data_root=args.data_root, split=args.split)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=detection_collate_fn,
    )

    # 创建模型
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = build_efficientdet(
        num_classes=dataset.num_classes,  # 不要 +1
        compound_coef=config.get("compound_coef", 0),
        pretrained=False,
        bench="predict",  # 用 predict bench
    )
    # 注意：predict bench 的 state_dict 结构可能与 train bench 略有区别，通常直接 load 即可
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()

    print("Evaluating EfficientDet (predict bench) ...")

    # 收集预测与GT
    all_preds, all_gts = [], []
    with torch.no_grad():
        for images, targets in dataloader:
            # 记录GT
            for t in targets:
                all_gts.append({
                    "boxes": t["boxes"].cpu(),   # (M,4) xyxy
                    "labels": t["labels"].cpu(), # (M,)
                })
            # 推理
            images = [img.to(device) for img in images]
            outputs = model(images)   # List[Dict]: {'detections': Tensor[max_det,6]}
            for out in outputs:
                det = out["detections"].detach().cpu()  # (K,6): x1,y1,x2,y2,score,label
                if det.numel() == 0:
                    all_preds.append({"boxes": torch.empty((0,4)), "scores": torch.empty(0), "labels": torch.empty(0, dtype=torch.long)})
                else:
                    boxes  = det[:, :4]
                    scores = det[:, 4]
                    labels = det[:, 5].long()
                    # 可选：阈值过滤
                    keep = scores >= 0.05
                    all_preds.append({
                        "boxes": boxes[keep],
                        "scores": scores[keep],
                        "labels": labels[keep],
                    })

    # 简化 PR/F1（逐图 IoU 匹配；或把 all_preds 转 COCO 格式用你现有 evaluate_coco_map）
    tp=fp=fn=0
    for gt, pred in zip(all_gts, all_preds):
        matched = greedy_match_iou(gt["boxes"], pred["boxes"], iou_threshold=args.iou_threshold)
        matched_pred = {p for _, p in matched}
        matched_gt   = {g for g, _ in matched}
        tp += len(matched)
        fp += (len(pred["boxes"]) - len(matched_pred))
        fn += (len(gt["boxes"]) - len(matched_gt))

    precision = tp / max(1, tp+fp)
    recall    = tp / max(1, tp+fn)
    f1        = 2*precision*recall / max(1e-8, precision+recall)

    results = {
        "split": args.split,
        "detection": {"precision": precision, "recall": recall, "f1": f1},
    }
    print(json.dumps(results, indent=2))
    if args.save_json:
        Path(args.save_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.save_json).write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

