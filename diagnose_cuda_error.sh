#!/bin/bash
# CUDA错误诊断脚本
# 用于快速定位YOLOv8训练中的CUDA错误

set -e

echo "=== CUDA错误诊断工具 ==="
echo ""

# 1. 检查环境版本
echo "1. 检查PyTorch/CUDA版本和GPU信息"
echo "-----------------------------------"
python - <<'PY'
import torch, platform
print(f"torch: {torch.__version__}")
print(f"cuda: {torch.version.cuda}")
print(f"cudnn: {torch.backends.cudnn.version()}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU count: {torch.cuda.device_count()}")
    print(f"GPU 0 name: {torch.cuda.get_device_name(0)}")
    print(f"GPU 0 capability: {torch.cuda.get_device_capability(0)}")
print(f"Python: {platform.python_version()}")
PY

echo ""
echo "NVIDIA驱动信息:"
nvidia-smi | sed -n '1,15p'

echo ""
echo "2. 检查数据标签类别范围"
echo "-----------------------------------"
if [ -d "data/train/labels" ]; then
    echo "训练集标签类别分布:"
    awk '{print $1}' data/train/labels/*.txt 2>/dev/null | sort -n | uniq -c | sort -rn | head -20
    echo ""
    echo "最大类别ID:"
    awk '{print $1}' data/train/labels/*.txt 2>/dev/null | sort -n | tail -1
    echo ""
    echo "检查agropest.yaml中的类别数量:"
    grep -A 20 "^names:" agropest.yaml | grep -c "^-" || echo "未找到names字段"
else
    echo "警告: data/train/labels 目录不存在"
fi

echo ""
echo "3. 检查是否有损坏的图像文件"
echo "-----------------------------------"
echo "扫描训练图像（这可能需要一些时间）..."
python - <<'PY'
from pathlib import Path
from PIL import Image
import sys

images_dir = Path("data/train/images")
if not images_dir.exists():
    print(f"警告: {images_dir} 不存在")
    sys.exit(0)

bad_files = []
total = 0
for img_path in list(images_dir.glob("*.jpg")) + list(images_dir.glob("*.png")):
    total += 1
    try:
        img = Image.open(img_path)
        img.verify()
    except Exception as e:
        bad_files.append((img_path.name, str(e)))

print(f"检查了 {total} 张图像")
if bad_files:
    print(f"发现 {len(bad_files)} 个损坏的文件:")
    for name, error in bad_files[:10]:
        print(f"  - {name}: {error}")
    if len(bad_files) > 10:
        print(f"  ... 还有 {len(bad_files) - 10} 个")
else:
    print("✓ 未发现损坏的图像")
PY

echo ""
echo "4. 检查标签文件格式"
echo "-----------------------------------"
if [ -d "data/train/labels" ]; then
    echo "检查前10个标签文件的行数和格式:"
    for f in $(ls data/train/labels/*.txt 2>/dev/null | head -10); do
        lines=$(wc -l < "$f")
        invalid=$(awk 'NF != 5 {print NR}' "$f" | wc -l)
        echo "  $(basename $f): $lines 行, $invalid 行格式错误"
    done
fi

echo ""
echo "5. 清理ADS残留文件"
echo "-----------------------------------"
find experiments -type f -name "*:Zone.Identifier" -delete 2>/dev/null && echo "✓ 已清理ADS残留文件" || echo "未找到ADS残留文件"

echo ""
echo "=== 诊断完成 ==="








