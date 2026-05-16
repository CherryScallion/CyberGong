# 安装依赖

## 基础依赖
```bash
pip install transformers peft bitsandbytes torch huggingface-hub pyyaml
```

## 或者使用 requirements.txt
```bash
pip install -r requirements.txt
```

## CUDA 支持 (GPU)

如果使用 NVIDIA GPU，安装对应的 CUDA 版本：

```bash
# CUDA 12.1
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# 或 CUDA 11.8
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

## 验证安装

```python
import torch
import transformers
import peft

print(f"PyTorch: {torch.__version__}")
print(f"Transformers: {transformers.__version__}")
print(f"PEFT: {peft.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
```

## 常见问题

### 1. bitsandbytes 安装失败

**问题:** Windows 上 bitsandbytes 安装失败

**解决:**
```bash
# 使用预编译的 wheel
pip install bitsandbytes==0.41.0

# 或跳过 4-bit 量化，使用 CPU 量化
# 修改 configs/infer.yaml 中 use_4bit: false
```

### 2. CUDA 版本不匹配

**问题:** `RuntimeError: CUDA out of memory` 或 `CUDA version mismatch`

**解决:**
```bash
# 检查 CUDA 版本
nvcc --version

# 重新安装匹配的 PyTorch
pip uninstall torch torchvision torchaudio -y
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### 3. 模型下载超时

**问题:** `timeout` 错误

**解决:**
```bash
# 增加超时时间
export HF_TIMEOUT=120
python src/download_model.py --max-workers 1
```

### 4. 内存溢出

**问题:** `MemoryError` 或推理时闪退

**解决:**
- 使用 4-bit 量化
- 减少 batch size
- 减少 max_new_tokens

## 推荐环境

- **OS**: Windows 10+, Ubuntu 20.04+, macOS 12+
- **Python**: 3.9 - 3.11
- **GPU**: NVIDIA RTX 3060+ (6GB+ VRAM)
- **内存**: 16GB+ RAM
- **存储**: 20GB+ 空余空间

## 性能测试

### 环境信息
```
GPU: RTX 3060 6GB
RAM: 16GB
CPU: AMD Ryzen 5 3600
```

### Base Model (4-bit)
- 加载时间: ~8 秒
- 首次推理: ~2 秒
- 后续推理: ~0.5-1 秒
- 显存占用: ~2GB

### Base + Adapter (4-bit)
- 加载时间: ~10 秒
- 推理时间: ~1-1.5 秒
- 显存占用: ~2.5GB
