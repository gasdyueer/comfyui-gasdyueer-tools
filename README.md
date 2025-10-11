# ComfyUI-Gasdyueer-Tools

一个强大的ComfyUI插件，为AI图像生成工作流提供多种实用工具。

## ✨ 功能特性

### 🖼️ 智能图像缩放器 (GasdyueerSmartScaler)
- **智能缩放**: 基于最大或最小边长自动缩放图像
- **像素控制**: 支持设置最大像素限制，避免内存溢出
- **整除要求**: 可设置尺寸整除要求，适配模型输入需求
- **高质量**: 使用Lanczos重采样算法保持图像质量

### 🏷️ 批量图像标记工具 (LoadImagesFromDirWithWD14Tagger)
- **WD14标签器**: 集成Waifu Diffusion标签识别模型
- **批量处理**: 自动处理目录中的所有图像文件
- **灵活输入**: 支持从目录加载或直接输入图像批次
- **自定义阈值**: 可调整通用标签和角色标签的置信度阈值
- **标签过滤**: 支持排除特定标签，替换下划线等自定义选项

### 🎨 LoRA加载器 (LoraLoaderFromDirModelOnly)
- **目录加载**: 从配置目录自动扫描所有LoRA模型
- **多格式支持**: 支持.safetensors、.ckpt、.pt、.pth格式
- **模型专用**: 专注于模型权重加载，简化工作流

### 📝 自然语言检测过滤器 (NLDetectFilter)
- **智能检测**: 基于字符数阈值自动识别自然语言文本
- **双输出**: 同时输出过滤后的标签和检测到的自然语言内容
- **中文支持**: 正确处理中文标点符号

## 🚀 安装方法

1. **进入ComfyUI插件目录**
   ```bash
   cd ComfyUI/custom_nodes
   ```

2. **下载插件**
   ```bash
   git clone https://github.com/gasdyueer/comfyui-gasdyueer-tools.git
   ```

3. **重启ComfyUI**
   重启ComfyUI应用以加载新插件

## ⚙️ 配置说明

### LoRA路径配置
编辑 `config.ini` 文件：
```ini
[TrainedLoraPath]
path = "output/loras"
```

**重要**: 需要在ComfyUI项目文件夹内的`output`目录下建立`loras`文件夹，用于存放训练好的LoRA模型文件。这个路径是相对于ComfyUI安装根目录的相对路径。

### WD14模型配置
需要下载WD14标签器模型文件到 `image_marking_tool/models/` 目录。

**推荐模型**:
访问 [https://huggingface.co/SmilingWolf/wd-eva02-large-tagger-v3](https://huggingface.co/SmilingWolf/wd-eva02-large-tagger-v3) 和 [https://huggingface.co/deepghs/wd14_tagger_with_embeddings](https://huggingface.co/deepghs/wd14_tagger_with_embeddings)
下载以下两个模型的 `.onnx` 和对应 `.csv` 文件：

1. `wd-eva02-large-tagger-v3` (来自SmilingWolf) - 目前数据集较新的模型，推荐使用
2. `wd-v1-4-moat-tagger-v2` - 通用标签器，性能均衡

下载后将文件放置在 `image_marking_tool/models/` 文件夹中。

## 📋 依赖要求

- `onnxruntime` - 用于WD14模型推理
- `numpy` - 数值计算
- `Pillow` - 图像处理
- `torch` - PyTorch深度学习框架

## 🎯 使用方法

### 智能图像缩放器
- **输入**: 图像张量、目标边长、缩放类型等参数
- **输出**: 缩放后的图像张量
- **适用场景**: 图像预处理，适配模型输入尺寸

### 批量图像标记工具
- **输入**: 图像目录路径或图像批次、模型选择、阈值参数
- **输出**: 处理的图像数量和对应的标签列表
- **适用场景**: 数据集标注、图像描述生成

### LoRA加载器
- **输入**: 基础模型、LoRA文件名、强度参数
- **输出**: 加载LoRA后的模型
- **适用场景**: 风格迁移、角色转换

### 自然语言检测过滤器
- **输入**: 文本字符串、自然语言阈值
- **输出**: 过滤后的标签文本和自然语言文本
- **适用场景**: 清理混合标签数据

## 🤝 贡献

欢迎提交Issue和Pull Request来改进这个项目！

## 📄 许可证

本项目采用MIT许可证。