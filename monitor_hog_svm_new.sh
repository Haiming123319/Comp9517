#!/bin/bash
# 监控新的 HOG+SVM 评估任务（带中间统计输出）

JOB_ID="7183112"
LOG_PATTERN="hog_svm_eval_new_${JOB_ID}"

echo "=== HOG+SVM 新评估任务监控 ==="
echo "任务 ID: ${JOB_ID}"
echo ""

# 检查任务状态
echo "=== 任务状态 ==="
qstat -f ${JOB_ID} 2>/dev/null | grep -E "Job_Name|job_state|resources_used.walltime" | head -3
echo ""

# 查找日志文件（尝试多种可能的命名方式）
LOG_FILE=$(find experiments/logs -name "*hog_svm_eval_new*" -type f 2>/dev/null | sort | tail -1)

if [ -z "$LOG_FILE" ]; then
    # 如果还是找不到，尝试通过任务ID查找
    LOG_FILE=$(find experiments/logs -name "*${JOB_ID}*" -type f 2>/dev/null | head -1)
fi

# 也检查 PBS 的错误/输出文件
if [ -z "$LOG_FILE" ]; then
    if [ -f "hog_svm_eval_new.e${JOB_ID}" ]; then
        LOG_FILE="hog_svm_eval_new.e${JOB_ID}"
    elif [ -f "hog_svm_eval_new.o${JOB_ID}" ]; then
        LOG_FILE="hog_svm_eval_new.o${JOB_ID}"
    fi
fi

# 查找最近修改的日志文件
if [ -z "$LOG_FILE" ]; then
    LOG_FILE=$(find experiments/logs -name "*hog_svm*" -type f -mmin -10 2>/dev/null | sort | tail -1)
fi

if [ -z "$LOG_FILE" ]; then
    echo "⚠️  日志文件未找到，任务可能还在启动中..."
    echo "正在查找所有可能的日志文件..."
    ls -lht experiments/logs/*hog_svm* 2>/dev/null | head -5
    echo ""
    echo "检查 PBS 输出文件..."
    ls -lht hog_svm_eval_new.* 2>/dev/null | head -3
    exit 1
fi

echo "=== 日志文件: ${LOG_FILE} ==="
echo ""

# 显示最新的进度信息
echo "=== 最新进度 ==="
tail -20 "${LOG_FILE}" | grep -E "Processing images|\[进度更新\]|累计检测" | tail -5

echo ""
echo "=== 检测统计（每50张图像更新一次）==="
grep "\[进度更新\]" "${LOG_FILE}" | tail -5

echo ""
echo "=== 最新日志输出（最后10行）==="
tail -10 "${LOG_FILE}"

echo ""
echo "=== 任务运行时间 ==="
qstat -f ${JOB_ID} 2>/dev/null | grep "resources_used.walltime" || echo "任务可能还在队列中"

