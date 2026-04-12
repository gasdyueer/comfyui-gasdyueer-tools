# ComfyUI-Gasdyueer-Tools

一个强大的ComfyUI插件，为AI图像生成工作流提供多种实用工具。

## ✨ 功能特性

### 🖼️ 基础图像处理工具集
- **智能图像缩放器 (GasdyueerSmartScaler)**: 基于最大或最小边长自动缩放图像，支持像素控制、整除要求和高质量Lanczos重采样
- **加载图像列表Gasdyueer (LoadImageListGasdyueer)**: 从目录加载图像列表，支持分辨率过滤、起始索引和最大数量限制
- **获取图像分辨率Gasdyueer (GetResolutionsOfImagesGasdyueer)**: 扫描目录中所有图像并返回不同的分辨率信息

### 🏷️ WD14图像标签工具
- **批量加载图像并添加WD14标签 (InterrogateImagesBetter)**: 集成Waifu Diffusion标签识别模型，批量处理目录中的图像文件
- **从目录加载图像列表 (LoadImagesListFromDir)**: 灵活加载图像列表，支持子文件夹搜索和图像数量限制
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

### 💾 图像保存模块 (GasdyueerImageSaver)
- **增强保存功能**: 支持自定义文件名模板、元数据保存和工作流保存
- **多种格式**: 支持PNG、JPG、WebP格式保存，可优化图像质量
- **完整元数据**: 保存提示词、模型信息、LoRA参数等完整生成信息
- **并发安全**: 线程安全的计数器管理和文件生成

### 🤖 LM Studio LLM模块
- **LM Studio Chat (LMStudioChatNode)**: 完整的LM Studio聊天节点，支持多模态输入（图像+文本）
- **LM Studio Simple (LMStudioSimpleNode)**: 简易版LLM节点，适合快速文本生成
- **万能输入端口**: 支持任意类型的数据连接，灵活集成到工作流中
- **动态模型列表**: 自动从LM Studio获取可用模型列表
- **参数可调**: 支持温度、top-p、top-k、重复惩罚等参数调整

### 🔖 VLM图片打标签模块 (LMStudioImageToTagsNode)
- **多模态理解**: 调用LM Studio VLM模型进行图片理解和描述生成
- **Danbooru标签搜索**: 结合DanbooruSearch后端，根据描述搜索相关标签
- **智能推荐**: 使用共现分析推荐相关标签，提高标签质量
- **参数可调**: 支持热度权重、NSFW过滤、中文分词等参数

### 🖼️ 图像网格模块 (MakeGridFromBatch)
- **网格排列**: 将批量图像排列成指定行列的网格
- **智能缩放**: 自动缩放图像以适应网格，保持纵横比
- **分辨率限制**: 支持最大分辨率限制，防止内存溢出
- **方形网格**: 支持强制方形网格布局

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
path = "E:\AI\Comfyui_new\ComfyUI\output\loras"
```

**重要**:
1. 将路径修改为你本地ComfyUI安装目录中`output/loras`文件夹的实际路径
2. 需要在ComfyUI项目文件夹内的`output`目录下建立`loras`文件夹，用于存放训练好的LoRA模型文件
3. 可以使用相对路径（如`"output/loras"`）或绝对路径（如`"E:\AI\Comfyui_new\ComfyUI\output\loras"`）
4. 路径分隔符使用双反斜杠`\\`或正斜杠`/`均可

### WD14模型配置
需要下载WD14标签器模型文件到 `image_marking_tool/models/` 目录。

**推荐模型**:
访问 [https://huggingface.co/SmilingWolf/wd-eva02-large-tagger-v3](https://huggingface.co/SmilingWolf/wd-eva02-large-tagger-v3) 和 [https://huggingface.co/deepghs/wd14_tagger_with_embeddings](https://huggingface.co/deepghs/wd14_tagger_with_embeddings)
下载以下两个模型的 `.onnx` 和对应 `.csv` 文件：

1. `wd-eva02-large-tagger-v3` (来自SmilingWolf) - 目前数据集较新的模型，推荐使用
2. `wd-v1-4-moat-tagger-v2` - 通用标签器，性能均衡

下载后将文件放置在 `image_marking_tool/models/` 文件夹中。

### LM Studio配置
LM Studio LLM模块和VLM图片打标签模块需要LM Studio运行并加载相应模型：

1. **安装LM Studio**: 从 [lmstudio.ai](https://lmstudio.ai/) 下载并安装LM Studio
2. **启动服务**: 在LM Studio中加载模型后，确保API服务已启动（默认地址：`http://localhost:1234`）
3. **模型要求**:
   - 对于文本生成：任何支持的聊天模型
   - 对于VLM图片打标签：需要视觉语言模型（VLM）支持多模态输入

### DanbooruSearch后端配置
VLM图片打标签模块需要DanbooruSearch后端服务：

1. **获取DanbooruSearch**: 访问相关项目获取后端服务
2. **启动服务**: 按照项目说明启动DanbooruSearch后端（默认地址：`http://localhost:8000`）
3. **验证连接**: 确保后端服务正常运行，可通过 `http://localhost:8000/health` 检查健康状态

### 前端JS扩展
插件包含前端JS扩展，位于 `web/` 目录：
- **自动加载**: ComfyUI会自动加载 `web/js/` 目录下的JavaScript文件
- **功能增强**: 提供LM Studio模型列表动态加载、UI优化等功能
- **无需配置**: 插件自动注册WEB_DIRECTORY，ComfyUI会处理前端资源加载

## 📋 依赖要求

### 核心依赖（所有模块都需要）
- `torch` - PyTorch深度学习框架
- `Pillow` - 图像处理
- `numpy` - 数值计算

### WD14图像标签模块
- `onnxruntime` - 用于WD14模型推理

### LM Studio LLM模块和VLM图片打标签模块
- **无额外Python依赖** - 使用标准库`urllib`进行HTTP请求
- **需要外部服务**:
  - LM Studio桌面应用（提供本地LLM/VLM服务）
  - DanbooruSearch后端（仅VLM图片打标签模块需要）

### 图像保存模块
- **无额外依赖** - 使用ComfyUI内置的文件路径管理

### 图像网格模块
- **无额外依赖** - 使用PyTorch内置的插值函数

### 前端扩展
- **无需安装** - 纯JavaScript，由ComfyUI自动加载

### 安装依赖
如果使用ComfyUI的便携版或需要手动安装依赖，可以使用以下命令：
```bash
# 基础依赖
pip install torch Pillow numpy

# WD14模块依赖
pip install onnxruntime
```

注意：LM Studio模块不需要额外Python包，但需要LM Studio应用本身运行。

## 🔧 模块启动说明

### 基础模块
- **图像处理工具**、**WD14标签工具**、**LoRA加载器**、**自然语言检测过滤器**：安装后立即可用
- **图像保存模块**：无需额外配置，直接使用

### LM Studio相关模块
1. **启动LM Studio**：下载并安装LM Studio，启动应用并加载所需模型
2. **确保API服务运行**：LM Studio默认在 `http://localhost:1234` 提供API服务
3. **在ComfyUI中使用**：
   - 添加`LM Studio Chat`或`LM Studio Simple`节点
   - 输入服务地址（默认为`http://localhost:1234`）
   - 选择已加载的模型
   - 配置参数并运行

### VLM图片打标签模块
1. **启动LM Studio**：加载支持多模态的VLM模型
2. **启动DanbooruSearch后端**：按照项目说明启动服务（默认`http://localhost:8000`）
3. **在ComfyUI中使用**：
   - 添加`LM Studio Image To Tags`节点
   - 连接图像输入
   - 配置VLM服务地址和模型
   - 配置DanbooruSearch后端地址
   - 调整搜索参数并运行

### 前端JS扩展
- 自动加载：重启ComfyUI后，前端JS扩展会自动生效
- 功能包括：LM Studio模型列表动态刷新、UI优化等

### 在ComfyUI中找到节点
在ComfyUI节点菜单中，所有节点都归类在`Gasdyueer`类别下：
- **Gasdyueer/Image**: 基础图像处理工具
- **Gasdyueer/image_marking_tool**: WD14图像标签工具
- **Gasdyueer/load_lora**: LoRA加载器
- **Gasdyueer/str_tools**: 自然语言检测过滤器
- **Gasdyueer/Image Saver**: 图像保存模块
- **Gasdyueer/LLM**: LM Studio LLM模块
- **Gasdyueer/BetterTagger**: VLM图片打标签模块
- **Gasdyueer/image**: 图像网格模块

## 🎯 使用方法

### 基础图像处理工具
- **智能图像缩放器 (GasdyueerSmartScaler)**
  - **输入**: 图像张量、目标边长、缩放类型、最大像素限制、整除要求
  - **输出**: 缩放后的图像张量
  - **适用场景**: 图像预处理，适配模型输入尺寸

- **加载图像列表Gasdyueer (LoadImageListGasdyueer)**
  - **输入**: 目录路径、起始索引、最大图像数、分辨率过滤
  - **输出**: 图像列表、掩码列表、索引列表、文件名列表、宽度、高度、列表长度
  - **适用场景**: 批量加载图像文件，支持分辨率筛选

- **获取图像分辨率Gasdyueer (GetResolutionsOfImagesGasdyueer)**
  - **输入**: 目录路径
  - **输出**: 分辨率信息字符串（如"宽x高: 512x512, 768x768"）
  - **适用场景**: 快速查看目录中图像的分辨率分布

### WD14图像标签工具
- **批量加载图像并添加WD14标签 (InterrogateImagesBetter)**
  - **输入**: 图像目录路径或图像批次、模型选择、通用/角色阈值、标签过滤选项
  - **输出**: 处理的图像数量和对应的标签列表
  - **适用场景**: 数据集标注、图像描述生成、标签提取

- **从目录加载图像列表 (LoadImagesListFromDir)**
  - **输入**: 目录路径、是否加载子文件夹、图像数量限制、起始索引
  - **输出**: 图像列表、掩码列表、文件路径列表
  - **适用场景**: 灵活加载图像文件列表，支持批量处理

### LoRA加载器 (LoraLoaderFromDirModelOnly)
- **输入**: 基础模型、LoRA文件名、模型强度、CLIP强度
- **输出**: 加载LoRA后的模型
- **适用场景**: 风格迁移、角色转换、模型微调应用

### 自然语言检测过滤器 (NLDetectFilter)
- **输入**: 文本字符串、自然语言阈值
- **输出**: 过滤后的标签文本和自然语言文本
- **适用场景**: 清理混合标签数据，分离自然语言描述和标签

### 图像保存模块 (GasdyueerImageSaver)
- **输入**: 图像张量、模型信息、LoRA信息、生成参数（步数、采样器、种子等）、提示词、文件名模板、输出路径、文件格式
- **输出**: 保存的图像文件（无返回值，直接保存到磁盘）
- **适用场景**: 完整保存生成结果，包含所有元数据信息，便于后期管理和分析

### LM Studio LLM模块
- **LM Studio Chat (LMStudioChatNode)**
  - **输入**: 用户提示词、LM Studio服务地址、模型选择、系统提示词、温度等参数、可选图像输入
  - **输出**: 生成的文本、万能输出端口
  - **适用场景**: 文本生成、图像描述、多模态对话

- **LM Studio Simple (LMStudioSimpleNode)**
  - **输入**: 用户提示词、可选服务地址、模型、系统提示词、输入文本
  - **输出**: 生成的文本
  - **适用场景**: 快速文本生成，简化参数配置

### VLM图片打标签模块 (LMStudioImageToTagsNode)
- **输入**: 图像、LM Studio服务地址（VLM）、模型选择、DanbooruSearch后端地址、VLM参数（温度、上下文长度）、搜索参数（top_k、limit、热度权重等）
- **输出**: 逗号分隔的标签、标签列表、VLM原始描述、搜索结果JSON
- **适用场景**: 自动化图片标签生成，结合VLM理解和Danbooru标签数据库

### 图像网格模块 (MakeGridFromBatch)
- **输入**: 图像批次、网格宽度、网格高度、是否方形网格、最大分辨率
- **输出**: 组合后的网格图像
- **适用场景**: 批量图像展示、比较、预览，制作图像拼贴

## 🤝 贡献

欢迎提交Issue和Pull Request来改进这个项目！

## 📄 许可证

本项目采用MIT许可证。