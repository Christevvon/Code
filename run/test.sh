#!/bin/bash
set -e # 任何一步出错，脚本将立即停止

# --- 独立的模型测试脚本 ---

# 第1步：检查用户是否提供了要测试的实验名称
if [ -z "$1" ]; then
    echo "错误：您必须提供一个已经存在的实验名称作为参数！"
    echo "正确用法: sh ./run/test_only.sh <your_experiment_name>"
    exit 1
fi

# 第2步：从命令行第一个参数获取要测试的实验名称
TEST_EXP_NAME=$1

# 第3步：打印提示信息，方便确认
echo "========================================================"
echo "Running TEST for experiment: ${TEST_EXP_NAME}"
echo "========================================================"

# 第4步：运行 test.py
# 注意：测试时，我们只需要提供 --exp_name 和数据集名称即可。
# test.py 会根据 --exp_name 找到对应的输出目录，并从中加载最佳模型。
python3 test.py --exp-name "${TEST_EXP_NAME}" TKHMTH2000 \

# 第5步：在所有操作完成后打印结束信息
echo "Test for experiment ${TEST_EXP_NAME} finished."