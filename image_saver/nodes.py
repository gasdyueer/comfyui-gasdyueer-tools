import os
import json
import re
import numpy as np
import glob
import threading
from PIL import Image, PngImagePlugin
from datetime import datetime
import folder_paths  # type: ignore

class GasdyueerImageSaver:
    def __init__(self):
        self.output_dir = folder_paths.get_output_directory()
        self.type = "output"
        # 添加线程锁以确保并发安全
        self._lock = threading.Lock()

    @classmethod
    def INPUT_TYPES(s):
        # 获取资源列表
        return {
            "required": {
                # 图像输入
                "images": ("IMAGE",),

                # 核心参数 (必填)
                "kj_info": ("STRING",{"default": "", "multiline": False}),
                "model_name": ("STRING", {"default": "", "multiline": False}),
                "lora_name": ("STRING", {"default": "", "multiline": False}),

                "steps": ("INT", {"default": 20, "min": 1, "max": 10000}),
                "sampler_name": ("STRING", {"default": "", "multiline": False}),
                "scheduler": ("STRING", {"default": "", "multiline": False}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
                "cfg": ("FLOAT", {"default": 8.0, "min": 0.0, "max": 100.0, "step": 0.1}),

                # 提示词
                "positive_prompt": ("STRING", {"default": "", "multiline": True}),
                "negative_prompt": ("STRING", {"default": "", "multiline": True}),

                # 文件保存设置
                "filename_fmt": ("STRING", {"default": "ComfyUI_%date%_%counter%", "multiline": False}),
                "output_path": ("STRING", {"default": "date", "multiline": False}),
                "extension": (["png", "jpg", "webp"],),
                "optimize_image": ("BOOLEAN", {"default": False}),
                "save_workflow": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                # 可选参数
                "vae_name": ("STRING", {"default": "None", "multiline": False}),
                "clip_name": ("STRING", {"default": "None", "multiline": False}),
            },
            "hidden": {
                "prompt": "PROMPT", 
                "extra_pnginfo": "EXTRA_PNGINFO"
            },
        }

    RETURN_TYPES = ()
    FUNCTION = "save_images"
    OUTPUT_NODE = True
    CATEGORY = "Gasdyueer/Image Saver"

    def save_images(self, images, model_name, lora_name, steps, sampler_name, scheduler, seed, cfg,
                    positive_prompt, negative_prompt, filename_fmt, output_path, extension,
                    optimize_image, save_workflow, vae_name="None", clip_name="None",
                    prompt=None, extra_pnginfo=None, kj_info=None):

        # 1. 路径处理
        if output_path == "date":
            output_path = datetime.now().strftime("%Y-%m-%d")
        full_output_folder = os.path.join(self.output_dir, output_path)
        if not os.path.exists(full_output_folder):
            os.makedirs(full_output_folder, exist_ok=True)

        results = list()

        # 预处理lora_name
        lora_list = []
        if lora_name is None:
            pass # Handle None explicitly if needed, currently skipping
        elif "[" in lora_name and "]" in lora_name: # Simple check for list string
            try:
                # 尝试解析json格式的lora列表，如果失败则保持原样
                lora_name_parsed = json.loads(lora_name)
                if isinstance(lora_name_parsed, list):
                    for loran in lora_name_parsed:
                        # 兼容不同格式的lora信息
                        if isinstance(loran, dict):
                            lora_list.append(loran.get("display_name", "None"))
                        elif isinstance(loran, str):
                            lora_list.append(loran)
            except:
                pass 
            # finally:
            #     print(f"[GasdyueerImageSaver] Using original lora_name: {lora_list}")
        # 预处理model_name
        if model_name: # Check if not None/Empty
            if "." in model_name:
                model_name = model_name.split(".")[0]

        # 2. 构建元数据文本 (兼容 Prompt Reader 的格式)
        lora_str = f", Lora: {', '.join(lora_list)}" if lora_list else ""
        vae_str = f", VAE: {vae_name}" if vae_name and vae_name != "None" else ""
        clip_str = f", CLIP: {clip_name}" if clip_name and clip_name != "None" else ""

        # 简单的文本清理
        clean_pos = positive_prompt.replace("\n", " ").strip()
        clean_neg = negative_prompt.replace("\n", " ").strip()

        # 预处理 kj_info
        if kj_info:
            try:
                # 简单的字符串分割解析，可能不够健壮，但保持原有逻辑
                kj_info_dict = kj_info.split(",")
                kj_info_cleaned = {}
                for item in kj_info_dict:
                    if ":" in item:
                        parts = item.split(":", 1)
                        kj_info_cleaned[parts[0].strip()] = parts[1].strip()
                
                if "steps" in kj_info_cleaned:
                    steps = int(kj_info_cleaned["steps"])
                if "sampler_name" in kj_info_cleaned:
                    sampler_name = kj_info_cleaned["sampler_name"]
                if "scheduler" in kj_info_cleaned:
                    scheduler = kj_info_cleaned["scheduler"]
                if "cfg" in kj_info_cleaned:
                    cfg = float(kj_info_cleaned["cfg"])
                if "seed" in kj_info_cleaned:
                    seed = int(kj_info_cleaned["seed"])
            except Exception as e:
                print(f"[GasdyueerImageSaver] kj_info 解析错误: {e}")
        
        comment_text = (
            f"{clean_pos}\n"
            f"Negative prompt: {clean_neg}\n"
            f"Steps: {steps}, Sampler: {sampler_name}, Scheduler: {scheduler}, CFG scale: {cfg}, Seed: {seed}, "
            f"Model: {model_name}{lora_str}{vae_str}{clip_str}"
        )

        # 3. 遍历并保存图片
        for i, image in enumerate(images):
            # Tensor -> Numpy -> PIL
            img_tensor = 255.0 * image.cpu().numpy()
            img = Image.fromarray(np.clip(img_tensor, 0, 255).astype(np.uint8))

            # 生成文件名（使用优化后的方法）
            filename = self.generate_filename(filename_fmt, full_output_folder, extension, seed, i, model_name=model_name)
            file_path = os.path.join(full_output_folder, filename)

            # 准备 PNG 元数据
            metadata = None
            if extension == "png":
                metadata = PngImagePlugin.PngInfo()
                metadata.add_text("parameters", comment_text)

                if save_workflow:
                    if prompt is not None:
                        metadata.add_text("prompt", json.dumps(prompt))
                    if extra_pnginfo is not None:
                        for x in extra_pnginfo:
                            metadata.add_text(x, json.dumps(extra_pnginfo[x]))

            try:
                # 执行保存
                if extension == "png":
                    compress = 9 if optimize_image else 4
                    img.save(file_path, pnginfo=metadata, compress_level=compress)

                elif extension == "jpg":
                    quality = 80 if optimize_image else 95
                    img = img.convert("RGB")
                    img.save(file_path, quality=quality, optimize=optimize_image)

                elif extension == "webp":
                    quality = 80 if optimize_image else 95
                    img.save(file_path, quality=quality, lossless=(not optimize_image))

                # 添加到 UI 预览列表
                results.append({
                    "filename": filename,
                    "subfolder": output_path,
                    "type": self.type
                })

            except Exception as e:
                print(f"[GasdyueerImageSaver] Error saving {filename}: {e}")

        return {"ui": {"images": results}}

    def generate_filename(self, template, output_dir, extension, seed, index, model_name=""):
        """
        优化后的文件名生成方法 - 支持高效的 %counter% 处理
        """
        # 使用线程锁确保并发安全
        with self._lock:
            # 预计算固定变量，避免重复计算
            now = datetime.now()
            date_str = now.strftime("%Y-%m-%d")
            time_str = now.strftime("%H-%M-%S")

            # 先替换所有固定变量（只操作一次）
            filename = template.replace("%date%", date_str)
            filename = filename.replace("%time%", time_str)
            filename = filename.replace("%seed%", str(seed))
            filename = filename.replace("%model%", model_name)

            # 处理 %counter%
            if "%counter%" in filename:
                # 分离计数器部分和基础部分
                parts = filename.split("%counter%", 1)
                prefix = parts[0]
                suffix = parts[1] if len(parts) > 1 else ""

                # 这里的修改移除了会导致 ValueError 的 format 逻辑
                # 直接传递 prefix 和 suffix 到查找函数
                counter = self._find_next_counter(output_dir, prefix, suffix, extension)
                
                # 在这里进行最终的格式化，整数对应 :05d 是合法的
                filename = f"{prefix}{counter:05d}{suffix}"
            else:
                # 如果没有计数器且处于 batch 模式，自动追加索引防止覆盖
                if index > 0:
                    filename = f"{filename}_{index:02d}"

            return f"{filename}.{extension}"

    def _find_next_counter(self, output_dir, prefix, suffix, extension):
        """
        高效查找下一个可用的计数器值
        """
        # 构建搜索模式 (glob 使用 * 来匹配任意字符)
        # 注意：这里我们使用字符串拼接，而不是 format，避免了 format code 错误
        search_pattern = os.path.join(output_dir, f"{prefix}*{suffix}.{extension}")

        try:
            # 获取所有匹配的文件（一次性操作）
            existing_files = glob.glob(search_pattern)

            if not existing_files:
                return 1

            counter_numbers = []

            # 构建正则表达式模式
            # 转义 prefix 和 suffix 中的特殊字符，确保正则匹配准确
            # 正则表达式逻辑：开头匹配前缀 -> 捕获中间的数字 -> 匹配后缀 -> 匹配扩展名 -> 结尾
            regex_str = f"^{re.escape(prefix)}(\\d+){re.escape(suffix)}\\.{re.escape(extension)}$"
            counter_pattern = re.compile(regex_str)

            for file_path in existing_files:
                filename = os.path.basename(file_path)
                match = counter_pattern.match(filename)
                if match:
                    try:
                        counter_numbers.append(int(match.group(1)))
                    except ValueError:
                        continue

            if not counter_numbers:
                return 1

            # 找到下一个可用的编号
            return max(counter_numbers) + 1

        except Exception as e:
            print(f"[GasdyueerImageSaver] 计数器查找错误: {e}")
            # 出错时返回默认值
            return 1

# 模块功能描述
NODE_DESCRIPTION = "增强型图像保存节点，支持自定义文件名模板、元数据保存和工作流保存"

# 节点映射
NODE_CLASS_MAPPINGS = {
    "GasdyueerImageSaver": GasdyueerImageSaver
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "GasdyueerImageSaver": "Gasdyueer Image Saver"
}
