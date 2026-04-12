"""
LM Studio VLM 图片打标签节点 - comfyui-gasdyueer-tools 插件节点
用法: 输入图片 -> LM Studio VLM 模型描述 -> DanbooruSearch 后端搜索 -> 返回推荐 Tags
需要: LM Studio 运行并加载 VLM 模型 + DanbooruSearch 后端运行于 localhost:8000
"""

import asyncio
import base64
import io
import json
import logging
import urllib.request
import urllib.error
from typing import Any, Dict, List, Optional

try:
    import torch
    from PIL import Image
    has_pil = True
except ImportError:
    has_pil = False
    torch = None  # type: ignore[assignment, misc]
    Image = None  # type: ignore[assignment, misc]


logger = logging.getLogger(__name__)


# ============================================================================
# 默认配置
# ============================================================================

# DanbooruSearch 后端地址
DEFAULT_DANBOORU_SEARCH_URL = "http://localhost:8000"

# VLM 系统提示词 (简化版：直接输出关键词描述)
VLM_SYSTEM_PROMPT = "用自然语言描述图片，输出为一段不分段落的纯文本。"

# 默认用户提示词
DEFAULT_USER_PROMPT = "描述这张图片"


# ============================================================================
# 工具函数: IMAGE tensor <-> base64 PNG data URL
# ============================================================================

def _tensor_to_base64_data_url(image_tensor: Any, max_size: int = 1024, quality: int = 85) -> str:
    """将 ComfyUI IMAGE tensor 转换为 base64 编码的 data URL (JPEG 格式，自动缩放)"""
    if not has_pil:
        raise RuntimeError("PIL / torch 未安装，无法编码图片")

    if torch.is_tensor(image_tensor):  # type: ignore[reportOptionalMemberAccess]
        img = image_tensor
        if img.ndim == 4:
            img = img[0]
        img = img.cpu().float()
        if img.max() > 1.0:
            img = img / 255.0
        img = (img.clamp(0.0, 1.0) * 255).to(torch.uint8)  # type: ignore[reportOptionalMemberAccess]
        if img.shape[0] in (1, 3, 4):
            img = img.permute(1, 2, 0)
        arr = img.numpy()
    else:
        arr = image_tensor

    c = arr.shape[2] if arr.ndim == 3 else 1
    if c == 1:
        mode = "L"
    elif c == 3:
        mode = "RGB"
    elif c == 4:
        mode = "RGBA"
    else:
        mode = "RGB"

    pil_img = Image.fromarray(arr, mode=mode)  # type: ignore[reportOptionalMemberAccess]

    # 转换 RGBA/L 为 RGB (JPEG 不支持透明通道)
    if pil_img.mode in ("RGBA", "L", "P"):
        pil_img = pil_img.convert("RGB")

    # 自动缩放
    w, h = pil_img.size
    if max(w, h) > max_size:
        ratio = max_size / max(w, h)
        new_w = int(w * ratio)
        new_h = int(h * ratio)
        pil_img = pil_img.resize((new_w, new_h), Image.Resampling.LANCZOS)  # type: ignore[reportOptionalMemberAccess]
        logger.info(f"[ImageToTags] 图片已缩放: {w}x{h} -> {new_w}x{new_h}")

    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=quality)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _tensor_to_base64_data_url_safe(image_tensor: Any) -> Optional[str]:
    """安全版本: 失败时返回 None"""
    try:
        return _tensor_to_base64_data_url(image_tensor)
    except Exception as e:
        logger.warning(f"图片编码失败: {e}")
        return None


# ============================================================================
# DanbooruSearch API 客户端 (纯标准库，零外部依赖)
# ============================================================================

class DanbooruSearchClient:
    """DanbooruSearch 后端 API 客户端，使用 urllib.request，零外部依赖"""

    @staticmethod
    def _request_json(
        url: str,
        data: Optional[dict[str, Any]] = None,
        timeout: float = 30,
    ) -> dict[str, Any]:
        """通用 JSON HTTP 请求，支持 GET/POST"""
        headers = {"Content-Type": "application/json"}
        body = json.dumps(data).encode("utf-8") if data else None
        req = urllib.request.Request(
            url, data=body, headers=headers, method="POST" if data else "GET"
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            detail = ""
            if e.fp:
                detail = e.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {e.code}: {detail}") from e
        except urllib.error.URLError as e:
            raise RuntimeError(f"无法连接服务 ({url}): {e.reason}") from e

    @staticmethod
    def search(
        query: str,
        base_url: str = DEFAULT_DANBOORU_SEARCH_URL,
        top_k: int = 5,
        limit: int = 80,
        popularity_weight: float = 0.15,
        show_nsfw: bool = True,
        use_segmentation: bool = True,
        target_layers: Optional[List[str]] = None,
        target_categories: Optional[List[str]] = None,
        timeout: float = 30,
    ) -> dict[str, Any]:
        """POST /search -> 语义搜索 Danbooru tags

        Args:
            query: 搜索词，支持中英文自然语言描述
            top_k: 每个匹配层返回的最大候选数 (1-50)
            limit: 最终返回结果总条数上限 (1-500)
            popularity_weight: 热度权重 (0-1)，值越高越偏向高人气标签
            show_nsfw: 是否包含 NSFW 标签
            use_segmentation: 是否启用中文智能分词 (jieba)
            target_layers: 启用的语义匹配层
            target_categories: 返回结果的标签类型筛选
        """
        url = f"{base_url.rstrip('/')}/search"
        if target_layers is None:
            target_layers = ["英文", "中文扩展词", "释义", "中文核心词"]
        if target_categories is None:
            target_categories = ["General", "Character", "Copyright"]

        payload: Dict[str, Any] = {
            "query": query,
            "top_k": top_k,
            "limit": limit,
            "popularity_weight": popularity_weight,
            "show_nsfw": show_nsfw,
            "use_segmentation": use_segmentation,
            "target_layers": target_layers,
            "target_categories": target_categories,
        }

        return DanbooruSearchClient._request_json(url, data=payload, timeout=timeout)

    @staticmethod
    def related(
        tags: List[str],
        base_url: str = DEFAULT_DANBOORU_SEARCH_URL,
        limit: int = 50,
        show_nsfw: bool = True,
        timeout: float = 30,
    ) -> List[dict[str, Any]]:
        """POST /related -> 基于共现推荐相关 tags

        Args:
            tags: 种子标签列表 (Danbooru 英文标签名)
            limit: 返回条数上限 (1-200)
            show_nsfw: 是否包含 NSFW 标签

        Returns:
            List[RelatedTagOut]: 推荐标签列表，每个元素包含:
                - tag: 标签名
                - cn_name: 中文含义
                - category: 标签类型
                - nsfw: "1" 为 NSFW，"0" 为安全
                - cooc_count: 累计共现次数
                - cooc_score: 归一化共现分数
                - sources: 触发该推荐的种子标签列表
        """
        url = f"{base_url.rstrip('/')}/related"
        payload: Dict[str, Any] = {
            "tags": tags,
            "limit": limit,
            "show_nsfw": show_nsfw,
        }
        result = DanbooruSearchClient._request_json(url, data=payload, timeout=timeout)
        # /related API 返回的是 list[RelatedTagOut]
        return result if isinstance(result, list) else []

    @staticmethod
    def health_check(base_url: str = DEFAULT_DANBOORU_SEARCH_URL) -> bool:
        """GET /health -> 检查后端是否可用"""
        try:
            url = f"{base_url.rstrip('/')}/health"
            DanbooruSearchClient._request_json(url, timeout=5)
            return True
        except Exception:
            return False


# ============================================================================
# VLM API 调用 (支持 LM Studio 原生 API 和 OpenAI 兼容 API)
# ============================================================================

def call_vlm_api(
    base_url: str,
    model: str,
    image_data_url: str,
    user_prompt: str,
    system_prompt: str = "",
    temperature: float = 0.7,
    context_length: int = 2048,
    timeout: float = 120,
) -> str:
    """
    调用 VLM API，自动尝试两种格式:
    1. LM Studio 原生 API: POST /api/v1/chat
    2. OpenAI 兼容 API: POST /v1/chat/completions
    """
    errors = []

    # 方式1: LM Studio 原生 API
    try:
        logger.info("[VLM] 尝试 LM Studio 原生 API (/api/v1/chat)...")
        url = f"{base_url.rstrip('/')}/api/v1/chat"
        payload = {
            "model": model,
            "input": [
                {"type": "image", "data_url": image_data_url},
                {"type": "text", "content": user_prompt},
            ],
            "temperature": temperature,
            "context_length": context_length,
        }
        if system_prompt:
            payload["system_prompt"] = system_prompt

        result = DanbooruSearchClient._request_json(url, data=payload, timeout=timeout)
        output = result.get("output", [])
        for item in output:
            if isinstance(item, dict) and item.get("type") == "message":
                content = item.get("content", "")
                if content:
                    logger.info("[VLM] LM Studio 原生 API 成功")
                    return content
        raise RuntimeError("LM Studio API 返回空内容")
    except Exception as e:
        errors.append(f"LM Studio 原生 API: {e}")
        logger.warning(f"[VLM] LM Studio 原生 API 失败: {e}")

    # 方式2: OpenAI 兼容 API
    try:
        logger.info("[VLM] 尝试 OpenAI 兼容 API (/v1/chat/completions)...")
        url = f"{base_url.rstrip('/')}/v1/chat/completions"
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        # OpenAI 多模态格式: content 是数组
        messages.append({
            "role": "user",
            "content": [
                {"type": "text", "text": user_prompt},
                {"type": "image_url", "image_url": {"url": image_data_url}},
            ]
        })

        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": context_length,
        }

        result = DanbooruSearchClient._request_json(url, data=payload, timeout=timeout)
        choices = result.get("choices", [])
        if choices:
            content = choices[0].get("message", {}).get("content", "")
            if content:
                logger.info("[VLM] OpenAI 兼容 API 成功")
                return content
        raise RuntimeError("OpenAI API 返回空内容")
    except Exception as e:
        errors.append(f"OpenAI 兼容 API: {e}")
        logger.warning(f"[VLM] OpenAI 兼容 API 失败: {e}")

    # 两种方式都失败
    error_detail = "\n".join(errors)
    raise RuntimeError(f"VLM 调用失败，尝试了两种 API 格式:\n{error_detail}")


# ============================================================================
# 异步桥接工具
# ============================================================================

def _run_in_thread(fn, *args, **kwargs):
    """在同步上下文中通过线程池运行阻塞函数"""
    from threading import Thread
    result = None
    exc = None

    def target():
        nonlocal result, exc
        try:
            result = fn(*args, **kwargs)
        except Exception as e:
            exc = e

    t = Thread(target=target)
    t.start()
    t.join()
    if exc is not None:
        raise exc
    return result


# ============================================================================
# ComfyUI 节点定义
# ============================================================================

class LMStudioImageToTagsNode:

    """
    LM Studio VLM 图片打标签节点

    输入端口:
      - image (必填): 输入图片
      - base_url_vlm (必填): LM Studio 服务地址
      - model (必填): VLM 模型名称
      - base_url_search (可选): DanbooruSearch 后端地址
      - system_prompt ~ temperature: VLM 参数
      - top_k ~ show_nsfw: 搜索参数

    输出端口:
      - tags (STRING): 逗号分隔的推荐 tags
      - tags_list (LIST): tag 列表
      - vlm_description (STRING): VLM 原始描述
      - search_results (STRING): 搜索结果 JSON
    """

    @staticmethod
    def _list_models(base_url: str) -> List[str]:
        """GET /v1/models -> 获取可用模型列表"""
        url = f"{base_url.rstrip('/')}/v1/models"
        try:
            req = urllib.request.Request(url, method="GET")
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return [m["id"] for m in data.get("data", [])]
        except Exception as e:
            logger.warning(f"获取模型列表失败: {e}")
            return []

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "输入图片"}),
                "base_url_vlm": (
                    "STRING",
                    {
                        "default": "http://localhost:1234",
                        "tooltip": "LM Studio 服务地址 (VLM 模型)",
                    },
                ),
                "model": (
                    ["(请先连接 LM Studio 或点击右键刷新)"],
                    {
                        "tooltip": "VLM 模型名称 (从 LM Studio 自动获取)",
                    },
                ),
            },
            "optional": {
                "user_prompt": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": DEFAULT_USER_PROMPT,
                        "tooltip": "发送给 VLM 的用户提示词",
                    },
                ),
                "system_prompt": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": VLM_SYSTEM_PROMPT,
                        "tooltip": "VLM 系统提示词",
                    },
                ),
                "base_url_search": (
                    "STRING",
                    {
                        "default": DEFAULT_DANBOORU_SEARCH_URL,
                        "tooltip": "DanbooruSearch 后端地址",
                    },
                ),
                "temperature": (
                    "FLOAT",
                    {
                        "default": 0.7,
                        "min": 0.0,
                        "max": 2.0,
                        "step": 0.1,
                        "tooltip": "VLM 随机性 (0=确定, 2=高度随机)",
                    },
                ),
                "context_length": (
                    "INT",
                    {
                        "default": 2048,
                        "min": 1,
                        "max": 32768,
                        "step": 1,
                        "tooltip": "VLM 上下文长度",
                    },
                ),
                "top_k": (
                    "INT",
                    {
                        "default": 5,
                        "min": 1,
                        "max": 50,
                        "step": 1,
                        "tooltip": "每个匹配层返回的最大候选数 (1-50)",
                    },
                ),
                "limit": (
                    "INT",
                    {
                        "default": 80,
                        "min": 1,
                        "max": 500,
                        "step": 1,
                        "tooltip": "最终返回结果总条数上限 (1-500)",
                    },
                ),
                "popularity_weight": (
                    "FLOAT",
                    {
                        "default": 0.15,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.05,
                        "tooltip": "热度权重 (0=纯语义, 1=纯热度)",
                    },
                ),
                "use_segmentation": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "是否启用中文智能分词 (jieba)",
                    },
                ),
                "show_nsfw": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "是否包含 NSFW tags",
                    },
                ),
                "use_related": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "是否使用共现推荐补全 tags",
                    },
                ),
                "related_limit": (
                    "INT",
                    {
                        "default": 50,
                        "min": 1,
                        "max": 200,
                        "step": 1,
                        "tooltip": "共现推荐返回数量 (1-200)",
                    },
                ),
            },
            "hidden": {
                "unique_id": "UNIQUE_ID",
            },
        }

    RETURN_TYPES = ("STRING", "LIST", "STRING", "STRING")
    RETURN_NAMES = ("tags", "tags_list", "vlm_description", "search_results")
    FUNCTION = "execute"
    CATEGORY = "Gasdyueer/BetterTagger"
    DESCRIPTION = "调用 LM Studio VLM 模型 + DanbooruSearch 后端生成推荐 Tags"
    OUTPUT_NODE = True

    @classmethod
    def VALIDATE_INPUTS(cls, image, base_url_vlm, model, **kwargs):
        """第二层保险：允许任意模型值通过验证（JS会动态更新列表）"""
        if not base_url_vlm or not base_url_vlm.strip():
            return "LM Studio 服务地址不能为空"
        if not base_url_vlm.startswith(("http://", "https://")):
            return "服务地址必须以 http:// 或 https:// 开头"
        # model 允许任意值（包括JS动态获取的模型名）
        return True

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        """始终重新执行 (每次图片可能不同)"""
        return float("NaN")

    def execute(
        self,
        image: Any,
        base_url_vlm: str,
        model: str,
        user_prompt: str = DEFAULT_USER_PROMPT,
        system_prompt: str = VLM_SYSTEM_PROMPT,
        base_url_search: str = DEFAULT_DANBOORU_SEARCH_URL,
        temperature: float = 0.7,
        context_length: int = 2048,
        top_k: int = 5,
        limit: int = 80,
        popularity_weight: float = 0.15,
        use_segmentation: bool = True,
        show_nsfw: bool = True,
        use_related: bool = True,
        related_limit: int = 50,
        unique_id: str = "",
    ) -> dict[str, Any]:
        logger.info(f"[ImageToTags] 开始执行: model={model}, base_url={base_url_vlm}")

        # 1. 检查模型是否已选择
        if not model or not model.strip() or model == "(请选择模型)" or model.startswith("("):
            error_msg = "[错误] 请先从 LM Studio 选择一个 VLM 模型"
            logger.error(f"[ImageToTags] {error_msg}")
            return self._make_output(error_msg, [], error_msg, json.dumps({"error": error_msg}))

        # 2. 图片编码
        logger.info("[ImageToTags] 开始编码图片...")
        img_b64 = _tensor_to_base64_data_url_safe(image)
        if not img_b64:
            error_msg = "[错误] 图片编码失败"
            logger.error(f"[ImageToTags] {error_msg}")
            return self._make_output(error_msg, [], error_msg, json.dumps({"error": error_msg}))
        logger.info(f"[ImageToTags] 图片编码完成: {len(img_b64)} 字符")

        # 3. 调用 VLM 获取图片描述 (自动尝试两种 API 格式)
        prompt_text = user_prompt if user_prompt.strip() else DEFAULT_USER_PROMPT
        logger.info(f"[ImageToTags] 调用 VLM API, model={model}")

        try:
            vlm_description = _run_in_thread(
                call_vlm_api,
                base_url=base_url_vlm,
                model=model,
                image_data_url=img_b64,
                user_prompt=prompt_text,
                system_prompt=system_prompt.strip() if system_prompt else "",
                temperature=temperature,
                context_length=context_length,
                timeout=120,
            )
            logger.info(f"[ImageToTags] VLM 描述生成完成: {vlm_description[:100]}...")
        except Exception as e:
            error_msg = f"[VLM 错误] {e}"
            logger.error(f"[ImageToTags] VLM 调用失败: {e}", exc_info=True)
            return self._make_output(error_msg, [], error_msg, json.dumps({"error": error_msg}))

        # 确保 vlm_description 是字符串
        if not vlm_description or not isinstance(vlm_description, str):
            error_msg = "[错误] VLM 返回了无效的描述"
            return self._make_output(error_msg, [], error_msg, json.dumps({"error": error_msg}))

        # 3. 直接用 VLM 描述搜索 Danbooru tags
        target_categories = ["General", "Character", "Copyright"] if not show_nsfw else None

        logger.info(f"[ImageToTags] 调用 DanbooruSearch: base_url={base_url_search}, query={vlm_description[:80]}...")
        logger.debug(f"[ImageToTags] Search params: top_k={top_k}, limit={limit}, popularity_weight={popularity_weight}, use_segmentation={use_segmentation}")

        try:
            search_result = _run_in_thread(
                DanbooruSearchClient.search,
                query=vlm_description,
                base_url=base_url_search,
                top_k=top_k,
                limit=limit,
                popularity_weight=popularity_weight,
                show_nsfw=show_nsfw,
                use_segmentation=use_segmentation,
                target_categories=target_categories,
            )
            results = search_result.get("results", [])
            logger.info(f"[ImageToTags] DanbooruSearch 返回 {len(results)} 条结果")
        except Exception as e:
            error_msg = f"[搜索错误] {e}"
            logger.error(f"[ImageToTags] DanbooruSearch 调用失败: {e}", exc_info=True)
            return self._make_output(vlm_description, [], vlm_description, json.dumps({"error": error_msg, "vlm_description": vlm_description}))

        # 4. 提取分数最高的 tags
        primary_tags = []
        for r in results[:top_k]:
            tag = r.get("tag")
            if tag:
                primary_tags.append(tag)

        # 5. 共现推荐补全
        related_tags: List[str] = []

        if use_related and primary_tags:
            seed_tags = primary_tags[:5]
            try:
                related_result = _run_in_thread(
                    DanbooruSearchClient.related,
                    tags=seed_tags,
                    base_url=base_url_search,
                    limit=related_limit,
                    show_nsfw=show_nsfw,
                )

                existing_tags_lower = {t.lower() for t in primary_tags}
                # /related API 返回的是 list[RelatedTagOut]
                for r in related_result[:10]:
                    tag = r.get("tag") if isinstance(r, dict) else r
                    if tag and tag.lower() not in existing_tags_lower:
                        related_tags.append(tag)

            except Exception as e:
                logger.warning(f"共现推荐调用失败: {e}")

        # 6. 合并结果
        all_tags = primary_tags + [t for t in related_tags if t not in primary_tags]
        tags_str = ", ".join(all_tags)

        # 7. 构建结果摘要
        search_summary = {
            "vlm_description": vlm_description,
            "primary_tags": primary_tags,
            "related_tags": related_tags,
            "total_tags": len(all_tags),
        }

        logger.info(f"[ImageToTags] 执行完成: 生成 {len(all_tags)} 个 tags")
        return self._make_output(tags_str, all_tags, vlm_description, json.dumps(search_summary, ensure_ascii=False, indent=2))

    def _make_output(
        self,
        tags: str,
        tags_list: List[str],
        vlm_description: str,
        search_results: str,
    ) -> dict[str, Any]:
        """构建输出"""
        return {
            "ui": {"string": [tags]},
            "result": (tags, tags_list, vlm_description, search_results),
        }




# ============================================================================
# API 路由注册 (供前端 JS 调用获取模型列表)
# ============================================================================

def register_api_routes():
    """注册 HTTP API 路由 (需要 ComfyUI 环境)"""
    try:
        from server import PromptServer   # pyright: ignore[reportMissingImports]
        from aiohttp import web

        @PromptServer.instance.routes.get("/image_to_tags_node/models")
        async def get_models_route(request):
            """GET /image_to_tags_node/models?base_url=http://localhost:1234"""
            base_url = request.query.get(
                "base_url", "http://localhost:1234"
            )
            try:
                models = await asyncio.to_thread(
                    LMStudioImageToTagsNode._list_models, base_url
                )
                return web.json_response(models)
            except Exception as e:
                logger.warning(f"获取模型列表失败: {e}")
                return web.json_response([], status=200)

        logger.info("[ImageToTags Node] API 路由已注册 (/image_to_tags_node/)")
    except ImportError:
        logger.debug(
            "[ImageToTags Node] PromptServer 不可用，"
            + "API 路由未注册 (非 ComfyUI 环境)"
        )


# ============================================================================
# 节点注册
# ============================================================================

NODE_CLASS_MAPPINGS = {
    "LMStudioImageToTagsNode": LMStudioImageToTagsNode,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "LMStudioImageToTagsNode": "LM Studio Image To Tags",
}

NODE_DESCRIPTION = "调用 LM Studio VLM 模型 + DanbooruSearch 后端生成推荐 Tags"

__all__ = [
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
    "NODE_DESCRIPTION",
]

# 模块加载时: 注册 API 路由
register_api_routes()
