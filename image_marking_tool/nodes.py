import os
import torch
import numpy as np
import csv
from PIL import Image, ImageOps
import onnxruntime as ort
from onnxruntime import InferenceSession
import folder_paths  # type: ignore


# 假设 jxl 是一个全局变量或环境配置
# 如果ComfyUI本身支持JXL，通常会有相应的导入或配置
# 这里我们假设 jxl=False，如果要支持，需要确保JXL库已安装
jxl_support_enabled = False # 您可以根据需要设置为 True

# 模型目录：优先使用注册的 wd14_tagger 文件夹，否则用本地 models/
if folder_paths and hasattr(folder_paths, "folder_names_and_paths") and "wd14_tagger" in folder_paths.folder_names_and_paths:
    models_dir = folder_paths.get_folder_paths("wd14_tagger")[0]
else:
    models_dir = os.path.join(os.path.dirname(os.path.realpath(__file__)), "models")

def get_installed_models():
    onnx_files = [f for f in os.listdir(models_dir) if f.endswith(".onnx")]
    models = []
    for f in onnx_files:
        base = f[:-5]
        if os.path.exists(os.path.join(models_dir, base + ".csv")):
            models.append(base)
    return models

def tag_image(image: Image.Image, model_name: str, threshold=0.35, character_threshold=0.85,
              exclude_tags="", replace_underscore=False, trailing_comma=False):
    model_path = os.path.join(models_dir, model_name + ".onnx")
    csv_path = os.path.join(models_dir, model_name + ".csv")
    if not os.path.isfile(model_path) or not os.path.isfile(csv_path):
        raise FileNotFoundError(f"Model or CSV not found: {model_name}")

    # Load model
    ort_session = InferenceSession(model_path, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    input_meta = ort_session.get_inputs()[0]
    height = input_meta.shape[1]

    # Resize & pad to square while maintaining aspect ratio and ensuring minimum size
    # WD14 tagger works best with images that are not too small
    min_dimension = min(image.size)
    target_min = height // 2  # 至少是模型尺寸的一半，确保不会过度缩小

    # 计算缩放比例：确保图像不会被过度缩小，同时保持宽高比
    if min_dimension < target_min:
        # 图像太小，需要放大
        ratio = target_min / min_dimension
    else:
        # 图像足够大，计算合适的缩放比例
        # 确保最长边不超过模型尺寸，但保持宽高比
        max_dimension = max(image.size)
        if max_dimension > height:
            ratio = height / max_dimension
        else:
            ratio = 1.0  # 不缩放

    # 应用缩放
    new_size = (int(image.width * ratio), int(image.height * ratio))
    print(f"[DEBUG TAG] 原始尺寸: {image.size}, 目标尺寸: {new_size}, 比例: {ratio:.3f}")

    # 确保缩放后的尺寸不会太大（罕见情况）
    if max(new_size) > height:
        ratio = height / max(new_size)
        new_size = (int(new_size[0] * ratio), int(new_size[1] * ratio))
        print(f"[DEBUG TAG] 尺寸过大，调整为: {new_size}")

    image_resized = image.resize(new_size, Image.Resampling.LANCZOS)

    # 创建正方形画布并居中粘贴
    square = Image.new("RGB", (height, height), (255, 255, 255))
    square.paste(image_resized, ((height - new_size[0]) // 2, (height - new_size[1]) // 2))

    # Preprocess
    img_np = np.array(square).astype(np.float32)
    img_np = img_np[:, :, ::-1]  # RGB -> BGR
    img_np = np.expand_dims(img_np, 0)

    # Load tags
    tags = []
    general_index = character_index = None
    with open(csv_path, encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader)
        for i, row in enumerate(reader):
            if general_index is None and row[2] == "0":
                general_index = i
            elif character_index is None and row[2] == "4":
                character_index = i
            tag_text = row[1].replace("_", " ") if replace_underscore else row[1]
            tags.append(tag_text)

    if general_index is None:
        general_index = 0
    if character_index is None:
        character_index = len(tags)

    # Inference
    output_name = ort_session.get_outputs()[0].name
    probs = ort_session.run([output_name], {input_meta.name: img_np})[0][0]

    # Filter
    general = [(tags[i], probs[i]) for i in range(general_index, character_index) if probs[i] > threshold]
    character = [(tags[i], probs[i]) for i in range(character_index, len(tags)) if probs[i] > character_threshold]

    all_items = character + general
    exclude_set = {s.strip().lower() for s in exclude_tags.split(",") if s.strip()}
    filtered = [item for item in all_items if item[0].lower() not in exclude_set]

    # Format
    escaped = [t.replace("(", "\\(").replace(")", "\\)") for t, _ in filtered]
    if trailing_comma:
        result = ", ".join(t + "," for t in escaped)
    else:
        result = ", ".join(escaped)

    return result


class InterrogateImagesBetter:
    @classmethod
    def INPUT_TYPES(s):
        models = get_installed_models() or ["wd-v1-4-moat-tagger-v2"]
        return {
            "required": {
                "directory": ("STRING", {"default": "", "tooltip": "选择包含图像文件的目录路径（当process_from_input为False时使用）"}),
                "model": (models, {"tooltip": "选择要使用的WD14标签识别模型"}),
                "threshold": ("FLOAT", {"default": 0.35, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "通用标签的置信度阈值，低于此阈值的标签将被过滤"}),
                "character_threshold": ("FLOAT", {"default": 0.85, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "角色标签的置信度阈值，通常设为较高值以确保角色识别准确性"}),
            },
            "optional": {
                "images": ("IMAGE", {"tooltip": "直接输入图像批次（当process_from_input为True时使用）"}),
                "process_from_input": ("BOOLEAN", {"default": False, "tooltip": "启用后从images输入获取图像，否则从directory加载"}),
                "image_load_cap": ("INT", {"default": 0, "min": 0, "step": 1, "tooltip": "限制加载的图像数量，0表示无限制（仅directory模式）"}),
                "start_index": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "step": 1, "tooltip": "从目录中的第几个文件开始加载（从0开始计数，仅directory模式）"}),
                "replace_underscore": ("BOOLEAN", {"default": False, "tooltip": "是否将标签中的下划线替换为空格"}),
                "trailing_comma": ("BOOLEAN", {"default": False, "tooltip": "是否在每个标签后添加逗号"}),
                "exclude_tags": ("STRING", {"default": "", "multiline": False, "tooltip": "要排除的标签，用逗号分隔"}),
                "save_every_txt": ("BOOLEAN", {"default": False, "tooltip": "启用后会为每张图像保存标签结果为txt文件"}),
                "specific_tag": ("STRING", {"default": "", "multiline": False, "tooltip": "要在标签开头添加的特定标签，如果不为空则用逗号连接到原标签"}),
            }
        }

    RETURN_TYPES = ("INT", "STRING")
    RETURN_NAMES = ("count", "tags")
    OUTPUT_IS_LIST = (False, True)
    FUNCTION = "load_and_tag_images"
    OUTPUT_NODE = True
    CATEGORY = "Gasdyueer/image_marking_tool"

    def load_and_tag_images(self, directory: str, model: str, threshold: float, character_threshold: float,
                            images=None, process_from_input: bool = False, image_load_cap: int = 0,
                            start_index: int = 0, replace_underscore: bool = False, trailing_comma: bool = False,
                            exclude_tags: str = "", save_every_txt: bool = False, specific_tag: str = ""):

        if process_from_input:
            # 从输入图像处理模式
            if images is None:
                raise ValueError("启用process_from_input时必须提供images输入")

            print(f"[DEBUG] 输入模式：从images输入处理 {images.shape[0]} 张图像")

            tags_list = []

            # Convert tensor batch to list of PIL images
            batch_tensor = images.cpu().numpy()  # [B, H, W, C]
            batch_tensor = (batch_tensor * 255).clip(0, 255).astype(np.uint8)

            for idx in range(batch_tensor.shape[0]):
                # 转换为PIL图像
                pil_img = Image.fromarray(batch_tensor[idx])

                # 对图像进行标签识别
                tag_str = tag_image(
                    pil_img,
                    model,
                    threshold=threshold,
                    character_threshold=character_threshold,
                    exclude_tags=exclude_tags,
                    replace_underscore=replace_underscore,
                    trailing_comma=trailing_comma
                )
                if specific_tag.strip():
                    tag_str = specific_tag.strip() + ", " + tag_str
                tags_list.append(tag_str)

                # 如果启用保存 txt 文件功能，则保存标签为 txt 文件
                if save_every_txt:

                    txt_path = os.path.splitext(directory)[0] + '.txt'
                    try:
                        with open(txt_path, 'w', encoding='utf-8') as txt_file:
                            txt_file.write(tag_str)
                        print(f"[DEBUG] 已保存标签文件: {txt_path}")

                    except Exception as e:
                        print(f"警告：无法保存标签文件 {txt_path}: {str(e)}")

                print(f"[DEBUG] 图像 {idx}: 标签识别完成")

            num_loaded_images = len(tags_list)

            return {"ui": {"tags": tags_list}, "result": (num_loaded_images, tags_list)}

        else:
            # 从目录加载模式
            if not os.path.isdir(directory):
                raise FileNotFoundError(f"目录 '{directory}' 未找到。")

            # 获取有效图像文件列表
            valid_extensions = ['.jpg', '.jpeg', '.png', '.webp']
            if jxl_support_enabled:
                valid_extensions.append('.jxl')

            # 过滤文件，只保留有效图片文件
            dir_files = sorted([
                f for f in os.listdir(directory)
                if os.path.isfile(os.path.join(directory, f)) and any(f.lower().endswith(ext) for ext in valid_extensions)
            ])

            if not dir_files:
                raise FileNotFoundError(f"目录 '{directory}' 中没有找到任何支持的图片文件。")

            # 从 start_index 开始
            if start_index >= len(dir_files):
                raise IndexError(f"起始索引 {start_index} 超出文件列表范围 (共有 {len(dir_files)})。")
            dir_files = dir_files[start_index:]

            # 应用加载上限
            if image_load_cap > 0:
                dir_files = dir_files[:image_load_cap]

            if not dir_files:
                raise FileNotFoundError(f"根据 'start_index' 和 'image_load_cap' 设置后，没有可加载的图片。")

            image_paths = [os.path.join(directory, f) for f in dir_files]
            tags_list = []

            for idx, image_path in enumerate(image_paths):
                # 从路径中提取文件名
                f = os.path.basename(image_path)

                # 加载图像
                i = Image.open(image_path)
                i = ImageOps.exif_transpose(i)

                # 对图像进行标签识别
                tag_str = tag_image(
                    i,
                    model,
                    threshold=threshold,
                    character_threshold=character_threshold,
                    exclude_tags=exclude_tags,
                    replace_underscore=replace_underscore,
                    trailing_comma=trailing_comma
                )
                if specific_tag.strip():
                    tag_str = specific_tag.strip() + ", " + tag_str
                tags_list.append(tag_str)

                # 如果启用保存 txt 文件功能，则保存标签为 txt 文件
                if save_every_txt:
                    txt_filename = os.path.splitext(f)[0] + '.txt'
                    txt_path = os.path.join(directory, txt_filename)
                    try:
                        with open(txt_path, 'w', encoding='utf-8') as txt_file:
                            txt_file.write(tag_str)
                        print(f"[DEBUG] 已保存标签文件: {txt_path}")
                    except Exception as e:
                        print(f"警告：无法保存标签文件 {txt_path}: {str(e)}")

            num_loaded_images = len(tags_list)

            if num_loaded_images == 0:
                raise RuntimeError("未能加载任何图片，请检查目录和文件。")

            return {"ui": {"tags": tags_list}, "result": (num_loaded_images, tags_list)}


class LoadImagesListFromDir:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "directory": ("STRING", {"default": ""}),
                "is_load_subfolder": ("BOOLEAN", {"default": False, "label_on": "enabled", "label_off": "disabled"}),
            },
            "optional": {
                "image_load_cap": ("INT", {"default": 0, "min": 0, "step": 1}),
                "start_index": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "step": 1}),
                "load_always": ("BOOLEAN", {"default": False, "label_on": "enabled", "label_off": "disabled"}),
            }
        }

    RETURN_TYPES = ("IMAGE", "MASK", "STRING")
    RETURN_NAMES = ("IMAGE", "MASK", "FILE PATH")
    OUTPUT_IS_LIST = (True, True, True)

    FUNCTION = "load_images"

    CATEGORY = "Gasdyueer/image_marking_tool"

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        if 'load_always' in kwargs and kwargs['load_always']:
            return float("NaN")
        else:
            return hash(frozenset(kwargs))

    def load_images(self, directory: str, is_load_subfolder: bool, image_load_cap: int = 0, start_index: int = 0, load_always=False):
        if not os.path.isdir(directory):
            raise FileNotFoundError(f"Directory '{directory}' cannot be found.")
        if is_load_subfolder:
            dir_files = []
            for root, dirs, files in os.walk(directory):
                if root == directory:
                    # 只处理一级子文件夹
                    for subdir in dirs:
                        subdir_path = os.path.join(root, subdir)
                        for file in os.listdir(subdir_path):
                            if os.path.isfile(os.path.join(subdir_path, file)):
                                dir_files.append(os.path.join(subdir_path, file))
                    # 也包括根目录的文件
                    for file in files:
                        dir_files.append(os.path.join(root, file))
                else:
                    # 如果需要递归，可以在这里添加，但目前只处理一级子文件夹
                    pass
        else:
            dir_files = os.listdir(directory)
        if len(dir_files) == 0:
            raise FileNotFoundError(f"No files in directory '{directory}'.")

        # Filter files by extension
        valid_extensions = ['.jpg', '.jpeg', '.png', '.webp']
        if jxl_support_enabled:
            valid_extensions.append('.jxl')
        dir_files = [f for f in dir_files if any(f.lower().endswith(ext) for ext in valid_extensions)]

        dir_files = sorted(dir_files)

        # start at start_index
        dir_files = dir_files[start_index:]

        images = []
        masks = []
        file_paths = []

        limit_images = False
        if image_load_cap > 0:
            limit_images = True
        image_count = 0

        for image_path in dir_files:
            if os.path.isdir(image_path) and os.path.exists(image_path):
                continue
            if limit_images and image_count >= image_load_cap:
                break
            i = Image.open(image_path)
            i = ImageOps.exif_transpose(i)
            image = i.convert("RGB")
            image = np.array(image).astype(np.float32) / 255.0
            image = torch.from_numpy(image)[None,]

            if 'A' in i.getbands():
                mask = np.array(i.getchannel('A')).astype(np.float32) / 255.0
                mask = 1. - torch.from_numpy(mask)
            else:
                mask = torch.zeros((64, 64), dtype=torch.float32, device="cpu")

            images.append(image)
            masks.append(mask)
            file_paths.append(str(image_path))
            image_count += 1

        return (images, masks, file_paths)


# 模块功能描述
NODE_DESCRIPTION = "WD14图像标签工具，支持批量图像标签识别和从目录加载图像列表"

# 注册节点
NODE_CLASS_MAPPINGS = {
    "InterrogateImagesBetter": InterrogateImagesBetter,
    "LoadImagesListFromDir": LoadImagesListFromDir
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "InterrogateImagesBetter": "批量加载图像并添加WD14标签",
    "LoadImagesListFromDir": "从目录加载图像列表"
}