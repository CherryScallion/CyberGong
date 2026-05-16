@echo off
REM 快速启动脚本 - Windows 用户

echo.
echo ========================================
echo CyberGong: 个人风格语言模型推理系统
echo ========================================
echo.

if "%1"=="download" (
    echo [1] 下载模型
    python src/download_model.py %2 %3 %4
) else if "%1"=="chat" (
    echo [2] 聊天推理
    python src/chat.py %2 %3 %4 %5
) else if "%1"=="merge" (
    echo [3] 合并模型
    python src/merge_lora.py %2 %3 %4 %5
) else (
    echo 使用方法:
    echo.
    echo   launch.bat download      - 下载模型
    echo   launch.bat chat          - 启动聊天
    echo   launch.bat merge         - 合并 LoRA
    echo.
    echo 示例:
    echo   launch.bat download --model-id Qwen/Qwen2.5-1.5B
    echo   launch.bat chat --model-dir ./models/Qwen2.5-1.5B
    echo   launch.bat merge --adapter ./models/your-persona-lora
    echo.
)
