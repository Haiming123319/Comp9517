"""检查评估作业状态和结果。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# 自动添加项目根目录到 Python 路径
_project_root = Path(__file__).parent.parent.resolve()
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))


def main() -> None:
    experiments_dir = _project_root / "experiments"
    
    print("\n" + "="*80)
    print("📊 评估结果状态检查")
    print("="*80)
    
    models = {
        "YOLOv8": experiments_dir / "yolov8" / "test_metrics.json",
        "RT-DETR": experiments_dir / "rt_detr" / "test_metrics.json",
        "Faster R-CNN": experiments_dir / "faster_rcnn" / "test_metrics.json",
        "EfficientDet": experiments_dir / "efficientdet" / "test_metrics.json",
        "HOG+SVM": experiments_dir / "hog_svm" / "test_metrics.json",
    }
    
    completed = []
    pending = []
    
    for model_name, metrics_path in models.items():
        if metrics_path.exists():
            try:
                with metrics_path.open("r", encoding="utf-8") as f:
                    data = json.load(f)
                    completed.append((model_name, metrics_path, data))
                    print(f"✅ {model_name:<20}: 评估完成")
                    if "detection" in data:
                        det = data["detection"]
                        map50 = det.get("metrics/mAP50(B)", det.get("mAP50", det.get("mAP", "N/A")))
                        print(f"   mAP@0.5: {map50}")
            except Exception as e:
                print(f"⚠️  {model_name:<20}: 文件存在但读取失败 - {e}")
                pending.append((model_name, metrics_path))
        else:
            print(f"⏳ {model_name:<20}: 等待评估...")
            pending.append((model_name, metrics_path))
    
    print("\n" + "-"*80)
    print(f"完成: {len(completed)}/{len(models)}")
    print(f"待完成: {len(pending)}/{len(models)}")
    
    if completed:
        print("\n✅ 已完成的评估:")
        for model_name, path, data in completed:
            print(f"  - {model_name}: {path}")
    
    if pending:
        print("\n⏳ 待完成的评估:")
        for model_name, path in pending:
            print(f"  - {model_name}: {path}")
    
    print("\n" + "="*80)
    print("💡 提示: 运行 'qstat -u $USER' 查看作业状态")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()

