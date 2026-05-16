#!/bin/bash
# 快速启动脚本 - Linux/Mac 用户

echo ""
echo "========================================"
echo "CyberGong: 个人风格语言模型推理系统"
echo "========================================"
echo ""

case "$1" in
    download)
        echo "[1] 下载模型"
        python src/download_model.py "${@:2}"
        ;;
    chat)
        echo "[2] 聊天推理"
        python src/chat.py "${@:2}"
        ;;
    merge)
        echo "[3] 合并模型"
        python src/merge_lora.py "${@:2}"
        ;;
    *)
        echo "使用方法:"
        echo ""
        echo "  ./launch.sh download      - 下载模型"
        echo "  ./launch.sh chat          - 启动聊天"
        echo "  ./launch.sh merge         - 合并 LoRA"
        echo ""
        echo "示例:"
        echo "  ./launch.sh download --model-id Qwen/Qwen2.5-1.5B"
        echo "  ./launch.sh chat --model-dir ./models/Qwen2.5-1.5B"
        echo "  ./launch.sh merge --adapter ./models/your-persona-lora"
        echo ""
        ;;
esac
