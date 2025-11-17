#!/bin/bash
# 监控评估作业进度

JOB_ID=$(qstat -u $USER | grep eval_all | awk '{print $1}' | cut -d. -f1)

if [ -z "$JOB_ID" ]; then
    echo "❌ 未找到运行中的评估作业"
    echo "检查最近的日志文件:"
    ls -lt experiments/logs/eval_all_*.log 2>/dev/null | head -1
    exit 1
fi

echo "📊 评估作业状态: Job ID $JOB_ID"
echo ""

# 检查作业状态
qstat -f $JOB_ID 2>/dev/null | grep -E "Job_Name|Job_State|exec_host|resources_used"

echo ""
echo "📝 最新日志 (最后 20 行):"
echo "----------------------------------------"
LOG_FILE=$(ls -t experiments/logs/eval_all_${JOB_ID}*.log 2>/dev/null | head -1)
if [ -n "$LOG_FILE" ] && [ -f "$LOG_FILE" ]; then
    tail -20 "$LOG_FILE"
else
    echo "日志文件尚未生成"
fi

echo ""
echo "📊 评估结果状态:"
python scripts/check_evaluation_status.py

