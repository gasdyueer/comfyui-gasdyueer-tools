# ImageToTags Node 修改记录

## 日期：2026-03-22

---

## 一、模型选择器改造（STRING → COMBO）

### 修改目标
将模型输入从手动输入的文本框改为自动获取的下拉框。

### 修改内容

#### 1. Python 节点 (`image_to_tags_node.py`)

**修改前：**
```python
"model": (
    "STRING",
    {"default": "", "tooltip": "VLM 模型名称 (从 LM Studio 获取)"},
),
```

**修改后：**
```python
"model": (
    ["(请先连接 LM Studio 或点击右键刷新)"],  # 非空默认列表
    {"tooltip": "VLM 模型名称 (从 LM Studio 自动获取)"},
),
```

#### 2. JavaScript 前端 (`web/js/image_to_tags_node.js`)

**修改前：**
```javascript
function updateModelWidget(node, models) {
    // model 是 STRING 类型，直接设置值
    if (!w.value && models.length > 0) {
        w.value = models[0];
    }
}
```

**修改后：**
```javascript
function updateModelWidget(node, models) {
    // model 是 COMBO 类型，更新选项列表
    const cur = w.value;
    w.options.values = models;
    if (!models.includes(cur)) w.value = models[0] || "";
    node.setDirtyCanvas(true);
}
```

---

## 二、修复验证错误 "Value not in list"

### 问题描述
```
Value not in list: model: 'qwen3.5-4b' not in []
```

工作流保存的模型值在重新加载后无法通过验证，因为 INPUT_TYPES 返回空列表。

### 解决方案：三层保险

#### 第一层：默认占位选项
```python
"model": (
    ["(请先连接 LM Studio 或点击右键刷新)"],  # 非空默认列表
    ...
),
```

#### 第二层：VALIDATE_INPUTS 放行
```python
@classmethod
def VALIDATE_INPUTS(cls, image, base_url_vlm, model, **kwargs):
    """允许任意模型值通过验证（JS会动态更新列表）"""
    if not base_url_vlm or not base_url_vlm.strip():
        return "LM Studio 服务地址不能为空"
    if not base_url_vlm.startswith(("http://", "https://")):
        return "服务地址必须以 http:// 或 https:// 开头"
    return True  # model 允许任意值
```

#### 第三层：更早加载模型列表
```javascript
async beforeRegisterNodeDef(nodeType, nodeData, app) {
    // 在节点注册阶段就拦截并提前加载模型列表
    const origOnCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
        // 创建后立即获取模型
        setTimeout(() => {
            fetchModels(bu.value).then((models) => {
                updateModelWidget(this, models);
            });
        }, 100);
    };
}
```

---

## 三、VLM API 调用优化

### 问题描述
```
LM Studio VLM 调用失败: HTTP 500: "failed to process image"
```

### 解决方案

#### 1. 添加双 API 格式支持
```python
def call_vlm_api(base_url, model, image_data_url, ...):
    """调用 VLM API，自动尝试两种格式:
    1. LM Studio 原生 API: POST /api/v1/chat
    2. OpenAI 兼容 API: POST /v1/chat/completions
    """
```

#### 2. 图片自动压缩
```python
def _tensor_to_base64_data_url(image_tensor, max_size=1024, quality=85):
    """将图片转换为 JPEG 格式，自动缩放到 1024x1024 以内"""
    
    # 转换 RGBA/L 为 RGB (JPEG 不支持透明通道)
    if pil_img.mode in ("RGBA", "L", "P"):
        pil_img = pil_img.convert("RGB")

    # 自动缩放
    w, h = pil_img.size
    if max(w, h) > max_size:
        ratio = max_size / max(w, h)
        pil_img = pil_img.resize((new_w, new_h), Image.Resampling.LANCZOS)

    # 保存为 JPEG
    pil_img.save(buf, format="JPEG", quality=quality)
    return f"data:image/jpeg;base64,{b64}"
```

### 效果对比

| 指标 | 压缩前 | 压缩后 |
|------|--------|--------|
| 分辨率 | 964x1215 | 812x1024 |
| base64 大小 | 767KB | 111KB |
| 结果 | HTTP 500 失败 | ✅ 成功 |

---

## 四、日志记录增强

### 新增日志点
```python
# 执行开始
logger.info(f"[ImageToTags] 开始执行: model={model}, base_url={base_url_vlm}")

# 图片编码
logger.info(f"[ImageToTags] 图片编码完成: {len(img_b64)} 字符")

# VLM 调用
logger.info("[VLM] 尝试 LM Studio 原生 API (/api/v1/chat)...")
logger.info("[VLM] LM Studio 原生 API 成功")

# DanbooruSearch 调用
logger.info(f"[ImageToTags] DanbooruSearch 返回 {len(results)} 条结果")

# 执行完成
logger.info(f"[ImageToTags] 执行完成: 生成 {len(all_tags)} 个 tags")
```

---

## 五、经验总结

### 调试流程
1. **加日志**：先看到数据大小和具体值
2. **验证假设**：不要假设问题原因，用数据说话
3. **逐层排查**：从 API 格式 → 图片格式 → 图片大小

### 常见问题

| 错误 | 原因 | 解决方案 |
|------|------|----------|
| "Value not in list" | COMBO 空列表验证失败 | 添加默认占位 + VALIDATE_INPUTS |
| "failed to process image" | 图片太大 | 自动压缩到 1024x1024 |
| HTTP 500/400 | API 格式不兼容 | 尝试多种 API 格式 |

---

## 六、文件变更清单

| 文件 | 变更类型 | 说明 |
|------|----------|------|
| `better_tagger/image_to_tags_node.py` | 修改 | 模型选择器、VLM API、图片压缩、日志 |
| `web/js/image_to_tags_node.js` | 修改 | COMBO 更新方式、更早加载模型 |
