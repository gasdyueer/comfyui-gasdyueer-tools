"""
LM Studio Local LLM - comfyui-gasdyueer-tools 插件节点
用法: 确保 LM Studio 已启动并加载模型，默认监听 http://localhost:1234
"""

import asyncio
import base64
import io
import json
import logging
import urllib.request
import urllib.error
from typing import Any, Dict, List, Optional

# IMAGE tensor 转 base64 PNG (依赖 torch + PIL，ComfyUI 环境必定存在)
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
# OmniType 万能端口类型
# ============================================================================
# ComfyUI 通过类型的 __eq__ / __ne__ 决定端口能否连线。
# 让 __ne__ 始终返回 False -> 任何输出类型都能连入此端口。


class OmniType(str):
    """万能类型 - 允许任何类型的数据连入"""

    def __ne__(self, other: object) -> bool:
        return False


OMNI = OmniType("*")


# ============================================================================
# LM Studio API 客户端 (纯标准库，零外部依赖)
# ============================================================================


class LMStudioClient:
    """LM Studio OpenAI 兼容 API 客户端。使用 urllib.request，零外部依赖。"""

    DEFAULT_BASE_URL = "http://localhost:1234"

    @staticmethod
    def _request_json(
        url: str, data: Optional[dict[str, Any]] = None, timeout: float = 120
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
            raise RuntimeError(f"LM Studio HTTP {e.code}: {detail}") from e
        except urllib.error.URLError as e:
            raise RuntimeError(f"无法连接 LM Studio ({url}): {e.reason}") from e

    @staticmethod
    def list_models(base_url: str = DEFAULT_BASE_URL) -> List[str]:
        """GET /v1/models -> 获取可用模型列表"""
        url = f"{base_url.rstrip('/')}/v1/models"
        try:
            data = LMStudioClient._request_json(url)
            return [m["id"] for m in data.get("data", [])]
        except Exception as e:
            logger.warning(f"获取模型列表失败: {e}")
            return []

    @staticmethod
    def chat_completion(
        model: str,
        messages: List[Dict[str, str]],
        base_url: str = DEFAULT_BASE_URL,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        top_p: float = 0.9,
        top_k: int = 40,
        seed: Optional[int] = None,
        stop: Optional[List[str]] = None,
        repeat_penalty: float = 1.1,
        timeout: float = 300,
    ) -> str:
        """POST /v1/chat/completions -> 发送聊天补全请求，返回生成的文本"""
        url = f"{base_url.rstrip('/')}/v1/chat/completions"
        payload: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "top_p": top_p,
            "top_k": top_k,
            "presence_penalty": repeat_penalty,
        }
        if seed is not None:
            payload["seed"] = seed
        if stop:
            payload["stop"] = stop

        result = LMStudioClient._request_json(url, data=payload, timeout=timeout)

        choices = result.get("choices", [])
        if not choices:
            raise RuntimeError("LM Studio 返回空 choices")
        return choices[0].get("message", {}).get("content", "")

    @staticmethod
    def chat_completion_vl(
        model: str,
        input_items: List[Dict[str, Any]],
        base_url: str = DEFAULT_BASE_URL,
        system_prompt: str = "",
        temperature: float = 0.7,
        context_length: int = 2048,
        timeout: float = 300,
    ) -> str:
        """POST /api/v1/chat -> 支持多模态输入 (图文)
        
        根据 LM Studio API 规范，只发送支持的参数:
        model, input, temperature, context_length, system_prompt
        """
        url = f"{base_url.rstrip('/')}/api/v1/chat"
        payload: Dict[str, Any] = {
            "model": model,
            "input": input_items,
            "temperature": temperature,
            "context_length": context_length,
        }
        if system_prompt:
            payload["system_prompt"] = system_prompt

        result = LMStudioClient._request_json(url, data=payload, timeout=timeout)

        # 解析 output 数组，返回第一条 message 内容
        output = result.get("output", [])
        for item in output:
            if isinstance(item, dict) and item.get("type") == "message":
                return item.get("content", "")
        # 如果没有 message 类型，返回原始响应
        return json.dumps(result, ensure_ascii=False)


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
# IMAGE tensor -> base64 PNG data URL
# ============================================================================


def _tensor_to_base64_data_url(image_tensor: Any) -> str:
    """
    将 ComfyUI IMAGE tensor 转换为 base64 编码的 data URL。
    ComfyUI IMAGE 格式: (B, H, W, C) float32 [0, 1]
    """
    if not has_pil:
        raise RuntimeError("PIL / torch 未安装，无法编码图片")

    # 取第一张图 (batch dimension)
    if torch.is_tensor(image_tensor):  # type: ignore[reportOptionalMemberAccess]
        img = image_tensor
        if img.ndim == 4:
            img = img[0]  # (H, W, C)
        # 确保是 float32 [0, 1]
        img = img.cpu().float()
        if img.max() > 1.0:
            img = img / 255.0
        # 转为 uint8
        img = (img.clamp(0.0, 1.0) * 255).to(torch.uint8)  # type: ignore[reportOptionalMemberAccess]
        # CHW -> HWC
        if img.shape[0] in (1, 3, 4):
            img = img.permute(1, 2, 0)
        # 转为 numpy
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

    pil_img = Image.fromarray(arr, mode=mode)  # type: ignore[reportOptionalMemberAccess]  # pyright: ignore[reportOptionalMemberAccess]

    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _tensor_to_base64_data_url_safe(image_tensor: Any) -> str | None:
    """安全版本: 失败时返回 None"""
    try:
        return _tensor_to_base64_data_url(image_tensor)
    except Exception as e:
        logger.warning(f"图片编码失败: {e}")
        return None


# ============================================================================
# ComfyUI 节点定义
# ============================================================================


class LMStudioChatNode:
    """
    LM Studio 聊天节点 - 完整参数版。

    输入端口:
      - user_prompt (必填): 用户消息
      - base_url (必填): LM Studio 服务地址
      - model (必填): 模型名称 (动态下拉)
      - connect_text (可选, OMNI): 万能文本输入
      - system_prompt ~ stop (可选): 模型参数

    输出端口:
      - text (STRING): 生成的文本
      - any (OMNI): 万能输出 (可连入任何节点)
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "user_prompt": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "你好，请介绍一下你自己。",
                        "tooltip": "用户消息 (你的提问)",
                    },
                ),
                "base_url": (
                    "STRING",
                    {
                        "default": "http://localhost:1234",
                        "tooltip": "LM Studio 服务地址",
                    },
                ),
                "model": (
                    [],
                    {"tooltip": "从 LM Studio 获取的模型列表"},
                ),
            },
            "optional": {
                "image": ("IMAGE", {"tooltip": "输入图片 (可选，用于多模态模型)"}),
                "system_prompt": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "你是一个有帮助的 AI 助手。",
                        "tooltip": "系统提示词 (设定 AI 角色)",
                    },
                ),
                "connect_text": (
                    OMNI,
                    {"tooltip": "万能输入 - 接受任何类型的数据"},
                ),
                "temperature": (
                    "FLOAT",
                    {
                        "default": 0.7,
                        "min": 0.0,
                        "max": 2.0,
                        "step": 0.1,
                        "tooltip": "随机性 (0=确定性, 2=高度随机)",
                    },
                ),
                "max_tokens": (
                    "INT",
                    {
                        "default": 2048,
                        "min": 1,
                        "max": 32768,
                        "step": 1,
                        "tooltip": "最大生成 token 数",
                    },
                ),
                "top_p": (
                    "FLOAT",
                    {
                        "default": 0.9,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.05,
                        "tooltip": "核采样阈值",
                    },
                ),
                "top_k": (
                    "INT",
                    {
                        "default": 40,
                        "min": 0,
                        "max": 200,
                        "step": 1,
                        "tooltip": "Top-K 采样",
                    },
                ),
                "repeat_penalty": (
                    "FLOAT",
                    {
                        "default": 1.1,
                        "min": 0.5,
                        "max": 2.0,
                        "step": 0.05,
                        "tooltip": "重复惩罚 (>1 抑制重复)",
                    },
                ),
                "seed": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 0xFFFFFFFFFFFFFFFF,
                        "step": 1,
                        "tooltip": "随机种子 (0=每次随机)",
                    },
                ),
                "stop": (
                    "STRING",
                    {"default": "", "tooltip": "停止序列，多个用换行分隔"},
                ),
            },
            "hidden": {
                "unique_id": "UNIQUE_ID",
            },
        }

    RETURN_TYPES = ("STRING", OMNI)
    RETURN_NAMES = ("text", "any")
    FUNCTION = "generate"
    CATEGORY = "Gasdyueer/LLM"
    DESCRIPTION = "调用本地 LM Studio 模型进行文本生成 (OpenAI 兼容 API)"
    OUTPUT_NODE = True

    @classmethod
    def VALIDATE_INPUTS(cls, user_prompt, base_url, **kwargs):
        """执行前验证输入参数"""
        if not user_prompt or not user_prompt.strip():
            return "用户消息 (user_prompt) 不能为空"
        if not base_url or not base_url.strip():
            return "LM Studio 服务地址 (base_url) 不能为空"
        if not base_url.startswith(("http://", "https://")):
            return "服务地址必须以 http:// 或 https:// 开头"
        return True

    def IS_CHANGED(self, **kwargs):
        """seed=0 时每次都重新执行，否则缓存"""
        if kwargs.get("seed", 0) == 0:
            return float("NaN")
        return None

    def generate(
        self,
        user_prompt: str,
        base_url: str,
        model: str,
        system_prompt: str = "",
        connect_text: str = "",
        image: Any = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        top_p: float = 0.9,
        top_k: int = 40,
        repeat_penalty: float = 1.1,
        seed: int = 0,
        stop: str = "",
        unique_id: str = "",
    ) -> dict[str, Any]:
        # 检查是否有图片输入
        has_image = image is not None

        if has_image:
            # 使用多模态 API
            input_items: List[Dict[str, Any]] = []

            # 图片
            img_b64 = _tensor_to_base64_data_url_safe(image)
            if not img_b64:
                result_text = "[错误] 图片编码失败"
                return {
                    "ui": {"string": [result_text]},
                    "result": (result_text, result_text),
                }
            input_items.append({"type": "image", "data_url": img_b64})

            # 文本
            prompt = user_prompt
            if connect_text is not None and str(connect_text).strip():
                ctx = str(connect_text).strip()
                prompt = f"[参考文本]:\n{ctx}\n\n[用户提问]:\n{user_prompt}"
            input_items.append({"type": "text", "content": prompt if prompt.strip() else "描述这张图片"})

            # 解析停止序列
            stop_list = (
                [s.strip() for s in stop.split("\n") if s.strip()] if stop else None
            )

            try:
                result_text = _run_in_thread(
                    LMStudioClient.chat_completion_vl,
                    model=model,
                    input_items=input_items,
                    base_url=base_url,
                    system_prompt=system_prompt.strip() if system_prompt else "",
                    temperature=temperature,
                    context_length=max_tokens,
                )
            except Exception as e:
                result_text = f"[LM Studio VL 错误] {e}"
                logger.error(f"LM Studio VL 调用失败: {e}")
        else:
            # 使用文本 API
            messages: List[Dict[str, str]] = []
            if system_prompt and system_prompt.strip():
                messages.append({"role": "system", "content": system_prompt.strip()})

            prompt = user_prompt
            if connect_text is not None and str(connect_text).strip():
                ctx = str(connect_text).strip()
                prompt = f"[参考文本]:\n{ctx}\n\n[用户提问]:\n{user_prompt}"
            messages.append({"role": "user", "content": prompt})

            # 解析停止序列
            stop_list = (
                [s.strip() for s in stop.split("\n") if s.strip()] if stop else None
            )

            try:
                result_text = _run_in_thread(
                    LMStudioClient.chat_completion,
                    model=model,
                    messages=messages,
                    base_url=base_url,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    top_p=top_p,
                    top_k=top_k,
                    seed=seed if seed > 0 else None,
                    stop=stop_list,
                    repeat_penalty=repeat_penalty,
                )
            except Exception as e:
                result_text = f"[LM Studio 错误] {e}"
                logger.error(f"LM Studio 调用失败: {e}")

        return {
            "ui": {"string": [result_text]},
            "result": (result_text, result_text),
        }


class LMStudioSimpleNode:
    """LM Studio 简易节点 - 仅保留核心参数，适合快速使用。"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "user_prompt": (
                    "STRING",
                    {"multiline": True, "default": "", "tooltip": "用户提示词"},
                ),
            },
            "optional": {
                "base_url": (
                    "STRING",
                    {"default": "http://localhost:1234", "tooltip": "LM Studio 服务地址"},
                ),
                "model": (
                    [],
                    {"tooltip": "模型名称 (从 LM Studio 获取)"},
                ),
                "system_prompt": (
                    "STRING",
                    {"multiline": True, "default": "", "tooltip": "系统提示词"},
                ),
                "input_text": (OMNI, {"tooltip": "万能输入端口"}),
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("text",)
    FUNCTION = "generate"
    CATEGORY = "Gasdyueer/LLM"
    DESCRIPTION = "LM Studio 简易文本生成 (默认参数)"
    OUTPUT_NODE = True

    def IS_CHANGED(self, **kwargs):
        return float("NaN")

    def generate(
        self,
        user_prompt: str,
        base_url: str = "http://localhost:1234",
        model: str = "",
        system_prompt: str = "",
        input_text: str = "",
        unique_id: str = "",
    ) -> dict[str, Any]:
        messages = []
        if system_prompt and system_prompt.strip():
            messages.append({"role": "system", "content": system_prompt.strip()})

        prompt = user_prompt
        if input_text and str(input_text).strip():
            ctx = str(input_text).strip()
            prompt = f"参考内容:\n{ctx}\n\n{user_prompt}"
        messages.append({"role": "user", "content": prompt})

        try:
            result = _run_in_thread(
                LMStudioClient.chat_completion,
                model=model,
                messages=messages,
                base_url=base_url,
            )
        except Exception as e:
            result = f"[错误] {e}"
            logger.error(f"LM Studio 调用失败: {e}")

        return {
            "ui": {"string": [result]},
            "result": (result,),
        }


# ============================================================================
# API 路由 (供前端 JS 调用获取模型列表等)
# ============================================================================


def register_api_routes():
    """注册 HTTP API 路由 (需要 ComfyUI 环境)"""
    try:
        from server import PromptServer   # pyright: ignore[reportMissingImports]
        from aiohttp import web

        @PromptServer.instance.routes.get("/lmstudio_node/models")
        async def get_models_route(request):
            """GET /lmstudio_node/models?base_url=http://localhost:1234"""
            base_url = request.query.get(
                "base_url", LMStudioClient.DEFAULT_BASE_URL
            )
            models = await asyncio.to_thread(LMStudioClient.list_models, base_url)
            return web.json_response(models)

        @PromptServer.instance.routes.post("/lmstudio_node/chat")
        async def chat_route(request):
            """POST /lmstudio_node/chat - 调试用直接聊天接口"""
            data = await request.json()
            try:
                result = await asyncio.to_thread(
                    LMStudioClient.chat_completion,
                    model=data.get("model", ""),
                    messages=data.get("messages", []),
                    base_url=data.get("base_url", LMStudioClient.DEFAULT_BASE_URL),
                    temperature=data.get("temperature", 0.7),
                    max_tokens=data.get("max_tokens", 2048),
                )
                return web.json_response({"content": result})
            except Exception as e:
                return web.json_response({"error": str(e)}, status=500)

        logger.info("[LMStudio Node] API 路由已注册 (/lmstudio_node/)")
    except ImportError:
        logger.debug(
            "[LMStudio Node] PromptServer 不可用，"
            + "API 路由未注册 (非 ComfyUI 环境)"
        )


# 模块功能描述
NODE_DESCRIPTION = "调用本地LM Studio模型进行文本生成和多模态理解（需LM Studio运行）"

# ============================================================================
# 节点注册 (供 __init__.py 汇总导入)
# ============================================================================

NODE_CLASS_MAPPINGS = {
    "LMStudioChatNode": LMStudioChatNode,
    "LMStudioSimpleNode": LMStudioSimpleNode,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "LMStudioChatNode": "LM Studio Chat",
    "LMStudioSimpleNode": "LM Studio Simple",
}

__all__ = [
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
]

# 模块加载时: 注册 API 路由
register_api_routes()
