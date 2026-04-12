import torch
from PIL import Image
import numpy as np
import os
import re
import logging

# 假设 MAX_RESOLUTION 在外部定义
MAX_RESOLUTION = 8192

# 辅助函数
def tensor2pil(image: torch.Tensor) -> Image.Image:
    """
    将 PyTorch 张量转换为 PIL 图像。
    Args:
        image: 形状为 (H, W, C) 的 PyTorch 张量，值范围 [0, 1]。
    Returns:
        PIL.Image.Image: 转换后的 PIL 图像。
    """
    if image.ndim > 3:  # 假设是 (B, H, W, C) 或者 (B, C, H, W)
        image = image[0]  # 取第一张图像

    # 确保是 (H, W, C) 形状
    if image.shape[0] == 3 and image.ndim == 3:  # (C, H, W)
        image = image.permute(1, 2, 0)

    return Image.fromarray(np.clip(255. * image.cpu().numpy(), 0, 255).astype(np.uint8))

def pil2tensor(image: Image.Image) -> torch.Tensor:
    """
    将 PIL 图像转换为 PyTorch 张量。
    Args:
        image: PIL.Image.Image 对象。
    Returns:
        torch.Tensor: 形状为 (1, H, W, C) 的 PyTorch 张量，值范围 [0, 1]。
    """
    return torch.from_numpy(np.array(image).astype(np.float32) / 255.0).unsqueeze(0)

def find_nearest_divisible(n: int, k: int) -> int:
    """
    找到最接近的能被k整除的数。
    Args:
        n: 原始数
        k: 整除数
    Returns:
        int: 最接近的能被k整除的数
    """
    quotient = n // k
    lower = quotient * k
    upper = (quotient + 1) * k

    # 如果原始数更接近下界，使用下界；否则使用上界
    if abs(n - lower) <= abs(n - upper):
        return lower
    else:
        return upper


class GasdyueerSmartScaler:
    scale_types = ["max", "min"]

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "images": ("IMAGE",),
                "edge_length": (
                    "INT",
                    {"default": 512, "min": 1, "max": MAX_RESOLUTION, "step": 1},
                ),
                "scale_by_type": (s.scale_types, {"default": "max"}),
                "max_limit_a": (
                    "INT",
                    {"default": 1024, "min": 1, "max": MAX_RESOLUTION, "step": 1},
                ),
                "max_limit_b": (
                    "INT",
                    {"default": 1024, "min": 1, "max": MAX_RESOLUTION, "step": 1},
                ),
                "divisible": ("BOOLEAN", {"default": False}),
                "divisor_k": (
                    "INT",
                    {"default": 8, "min": 1, "max": MAX_RESOLUTION, "step": 1},
                ),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    CATEGORY = "Gasdyueer/Image"
    FUNCTION = "smart_scale"

    def smart_scale(self, images, edge_length, scale_by_type, max_limit_a, max_limit_b, divisible, divisor_k):
        """
        智能缩放图像节点

        Args:
            images: 输入图像张量
            edge_length: 目标边长度
            scale_by_type: 缩放类型 ("max" 或 "min")
            max_limit_a: 最大限制长度A
            max_limit_b: 最大限制长度B
            divisible: 是否需要整除
            divisor_k: 整除数

        Returns:
            torch.Tensor: 缩放后的图像张量
        """
        original_height = images.shape[1]
        original_width = images.shape[2]

        # 计算初始缩放比例
        if scale_by_type == "max":
            # 按最大边缩放
            scale_factor = edge_length / max(original_width, original_height)
        else:
            # 按最小边缩放
            scale_factor = edge_length / min(original_width, original_height)

        # 确保不放大图像
        scale_factor = min(scale_factor, 1.0)

        # 计算目标尺寸
        target_width = int(original_width * scale_factor)
        target_height = int(original_height * scale_factor)

        # 确保最小尺寸为1
        target_width = max(1, target_width)
        target_height = max(1, target_height)

        # 检查是否超过最大像素限制 a*b
        max_pixels = max_limit_a * max_limit_b
        current_pixels = target_width * target_height

        while current_pixels > max_pixels and (target_width > 1 or target_height > 1):
            # 如果超过限制，需要进一步缩小
            scale_factor = max_pixels / current_pixels
            scale_factor = min(scale_factor, 1.0)  # 确保不放大

            target_width = int(original_width * scale_factor)
            target_height = int(original_height * scale_factor)

            # 确保最小尺寸为1
            target_width = max(1, target_width)
            target_height = max(1, target_height)

            current_pixels = target_width * target_height

        # 如果需要整除，调整到最接近的能被k整除的尺寸
        if divisible:
            target_width = find_nearest_divisible(target_width, divisor_k)
            target_height = find_nearest_divisible(target_height, divisor_k)

        # 确保调整后的尺寸仍然在限制内
        if target_width * target_height > max_pixels:
            # 如果调整后仍然超过限制，选择更小的尺寸
            if target_width > target_height:
                target_width = max_pixels // target_height
                target_width = find_nearest_divisible(target_width, divisor_k) if divisible else target_width
            else:
                target_height = max_pixels // target_width
                target_height = find_nearest_divisible(target_height, divisor_k) if divisible else target_height

        # 最终确保尺寸不小于1
        target_width = max(1, target_width)
        target_height = max(1, target_height)

        # 执行图像缩放
        results = []
        for image_tensor in images:
            img = tensor2pil(image_tensor).convert("RGB")
            # 使用高质量缩放
            img = img.resize((target_width, target_height), Image.Resampling.LANCZOS)
            results.append(pil2tensor(img))

        return (torch.cat(results, dim=0),)


class LoadImageListGasdyueer:

    @classmethod
    def INPUT_TYPES(s):
        return {"required": {"input_path": ("STRING", {"default": '', "multiline": False}),
                             "start_index": ("INT", {"default": 0, "min": 0, "max": 99999}),
                             "max_images": ("INT", {"default": 1, "min": 1, "max": 99999}),
                             "resolution": ("STRING", {"default": '', "multiline": False}),
               },
        }
    RETURN_TYPES = ("IMAGE", "MASK", "INT", "STRING", "INT", "INT", "INT",  )
    RETURN_NAMES = ("IMAGE", "MASK", "index", "filename", "width", "height", "list_length",  )
    OUTPUT_IS_LIST = (True, True, True, True, False, False, False, False)
    FUNCTION = "make_list"
    CATEGORY = "Gasdyueer/Image"


    def get_all_resolutions_types_of_images(self, input_path=None):
        in_path = input_path if input_path else ''
        resolutions = set()
        file_list = sorted(os.listdir(in_path), key=lambda s: sum(((s, int(n)) for s, n in re.findall(r'(\D+)(\d+)', 'a%s0' % s)), ()))
        for filename in file_list:
            img_path = os.path.join(in_path, filename)
            try:
                img = Image.open(img_path).convert("RGB")
                resolutions.add(img.size)  # (width, height)
            except Exception as e:
                logging.error(f"Error loading image {img_path}: {e}")
                continue
        return list(resolutions)
    def make_list(self, start_index, max_images, input_path=None, resolution=''):

        # Set the input path
        in_path = input_path if input_path else ''

        # resolution filter
        if resolution:
            match = re.match(r'(\d+)[xX](\d+)', resolution.strip())
            if match:
                res_width = int(match.group(1))
                res_height = int(match.group(2))
            else:
                return (None, None, [], [], 0, 0, 0, )

        # Check if the folder is empty
        if not os.listdir(in_path):
            return (None, None, [], [], 0, 0, 0, )

        file_list = sorted(os.listdir(in_path), key=lambda s: sum(((s, int(n)) for s, n in re.findall(r'(\D+)(\d+)', 'a%s0' % s)), ()))

        # Filter files by resolution if specified
        if resolution:
            filtered_files = []
            for filename in file_list:
                img_path = os.path.join(in_path, filename)
                try:
                    img = Image.open(img_path).convert("RGB")
                    if img.size == (res_width, res_height):
                        filtered_files.append(filename)
                except Exception as e:
                    logging.error(f"Error loading image {img_path}: {e}")
                    continue
            file_list = filtered_files

            if not file_list:
                return (None, None, [], [], 0, 0, 0, )

        image_list = []
        mask_list = []
        index_list = []
        filename_list = []

        # Ensure start_index is within bounds
        start_index = max(0, min(start_index, len(file_list) - 1))
        end_index = min(start_index + max_images, len(file_list))

        if start_index >= len(file_list):
            return (None, None, [], [], 0, 0, 0, )

        for num in range(start_index, end_index):
            filename = file_list[num]
            img_path = os.path.join(in_path, filename)

            try:
                img = Image.open(img_path).convert("RGB")
                tensor_img = pil2tensor(img)
                image_list.append(tensor_img)  # 直接添加到列表中，不进行拼接

                # Mask: 使用 RGBA 的 alpha 通道，但先转成 RGBA
                img_rgba = Image.open(img_path).convert("RGBA")
                tensor_rgba = pil2tensor(img_rgba)
                mask = tensor_rgba[:, :, :, 3] if tensor_rgba.shape[3] == 4 else torch.ones_like(tensor_rgba[:, :, :, 0])
                mask_list.append(mask.unsqueeze(0))  # 确保是 [1, H, W]

                index_list.append(num)
                filename_list.append(filename)

            except Exception as e:
                logging.error(f"Error loading image {img_path}: {e}")
                continue

        if not image_list:
            return (None, None, [], [], 0, 0, 0, )

        list_length = len(image_list)
        # 返回单个图像和mask，而不是拼接后的张量
        images_out = image_list  # 每个图像是一个单独的张量
        masks_out = mask_list   # 每个mask也是一个单独的张量

        # 如果需要，可以选择返回第一个图像的宽高，或者根据需求调整
        first_image = Image.open(os.path.join(in_path, file_list[start_index])).convert("RGB")
        width, height = first_image.size
        return (images_out, masks_out, index_list, filename_list, width, height, list_length,)

class GetResolutionsOfImagesGasdyueer:

    @classmethod
    def INPUT_TYPES(s):
        return {"required": {"input_path": ("STRING", {"default": '', "multiline": False}),
               },
        }
    RETURN_TYPES = ("STRING",)
    FUNCTION = "get_resolutions"
    CATEGORY = "Gasdyueer/Image"


    def get_resolutions(self, input_path=None):

        in_path = input_path if input_path else ''

        resolutions = set()
        file_list = sorted(os.listdir(in_path), key=lambda s: sum(((s, int(n)) for s, n in re.findall(r'(\D+)(\d+)', 'a%s0' % s)), ()))
        for filename in file_list:
            img_path = os.path.join(in_path, filename)
            try:
                img = Image.open(img_path).convert("RGB")
                resolutions.add(img.size)  # (width, height)
            except Exception as e:
                logging.error(f"Error loading image {img_path}: {e}")
                continue
        resolutions_content = '宽x高: '+', '.join([f"{res[0]}x{res[1]}" for res in resolutions])
        return (resolutions_content,)

# 模块功能描述
NODE_DESCRIPTION = "基础图像处理工具集，包含智能缩放、批量加载图像列表、获取图像分辨率等功能"

# 注册节点
NODE_CLASS_MAPPINGS = {
    "GasdyueerSmartScaler": GasdyueerSmartScaler,
    "LoadImageListGasdyueer": LoadImageListGasdyueer,
    "GetResolutionsOfImagesGasdyueer": GetResolutionsOfImagesGasdyueer,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "GasdyueerSmartScaler": "智能图像缩放器",
    "LoadImageListGasdyueer": "加载图像列表Gasdyueer",
    "GetResolutionsOfImagesGasdyueer": "获取图像分辨率Gasdyueer",
}
