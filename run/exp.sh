#!/bin/bash
set -e # 任何一步出错，脚本将立即停止

# --- 智能实验管理脚本 (推荐版) ---

# 第1步：从命令行获取本次实验的目的/名称
PURPOSE=${1:-"full_run"}

# 第2步：创建唯一的实验名称
TIMESTAMP=$(date +'%Y%m%d_%H%M%S')
UNIQUE_EXP_NAME="${TIMESTAMP}_${PURPOSE}"

# 第3步：打印开始信息
echo "========================================================"
echo "STARTING EXPERIMENT: ${UNIQUE_EXP_NAME}"
echo "========================================================"

# --- 第4步：运行训练 ---
# 注意：--exp_name 的值被替换成了我们的动态变量
echo "--- STAGE 1: TRAINING ---"
python3 train.py --exp-name "${UNIQUE_EXP_NAME}" \
--max-lr 1e-4 \
--train-bs 64 \
--val-bs 8 \
--weight-decay 0.01 \
--mask-ratio 0.4 \
--attn-mask-ratio 0.1 \
--max-span-length 8 \
--img-size 512 64 \
--proj 8 \
--dila-ero-max-kernel 2 \
--dila-ero-iter 1 \
--proba 0.5 \
--alpha 1 \
--total-iter 100000 \
--ema-decay 0.9995 \
TKHMTH2000

# --- 第5步：运行测试 ---
if [ $? -eq 0 ]; then
    echo "========================================================"
    echo "TRAINING FINISHED. STAGE 2: TESTING"
    echo "========================================================"
    # 测试时也使用同一个唯一的实验名称
    python3 test.py --exp-name "${UNIQUE_EXP_NAME}" \
--max-lr 1e-4 \
--train-bs 64 \
--val-bs 8 \
--weight-decay 0.01 \
--mask-ratio 0.4 \
--attn-mask-ratio 0.1 \
--max-span-length 8 \
--img-size 512 64 \
--proj 8 \
--dila-ero-max-kernel 2 \
--dila-ero-iter 1 \
--proba 0.5 \
--alpha 1 \
--total-iter 100000 \
--ema-decay 0.9995 \
TKHMTH2000
else
    echo "!!! TRAINING FAILED. SKIPPING TEST. !!!"
    exit 1
fi

echo "EXPERIMENT ${UNIQUE_EXP_NAME} FINISHED."