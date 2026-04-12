
import comfy.utils  # type: ignore
import comfy.sd  # type: ignore
import configparser
import os

# read config.ini to get the path of trained loras
config = configparser.ConfigParser()
config.read('config.ini')
trained_lora_path = config.get('TrainedLoraPath', 'path', fallback='')
if not trained_lora_path:
    trained_lora_path = "ComfyUI/output/loras"

def get_all_lora_model_path(path):
    lora_model_list = []
    if os.path.exists(path) and os.path.isdir(path):
        for root, dirs, files in os.walk(path):
            for file in files:
                if file.lower().endswith(('.safetensors', '.ckpt', '.pt', '.pth')):
                    full_path = os.path.join(root, file)
                    relative_path = os.path.relpath(full_path, path)
                    lora_model_list.append(relative_path)
    return lora_model_list

class LoraLoaderFromDirModelOnly:
    def __init__(self):
        self.loaded_lora = None

    @classmethod
    def INPUT_TYPES(s):
        return {"required": { "model": ("MODEL",),
                              "lora_name": (get_all_lora_model_path(trained_lora_path), ),
                              "strength_model": ("FLOAT", {"default": 1.0, "min": -100.0, "max": 100.0, "step": 0.01}),
                              }}
    RETURN_TYPES = ("MODEL",)
    FUNCTION = "load_lora_model_only"
    CATEGORY = "Gasdyueer/load_lora"


    def load_lora_model_only(self, model, lora_name, strength_model):
        return (self.load_lora(model, None, lora_name, strength_model, 0)[0],)

    def load_lora(self, model, clip, lora_name, strength_model, strength_clip):
        if strength_model == 0 and strength_clip == 0:
            return (model, clip)

        lora_path = os.path.join(trained_lora_path, lora_name)
        lora = None
        if self.loaded_lora is not None:
            if self.loaded_lora[0] == lora_path:
                lora = self.loaded_lora[1]
            else:
                self.loaded_lora = None

        if lora is None:
            lora = comfy.utils.load_torch_file(lora_path, safe_load=True)
            self.loaded_lora = (lora_path, lora)

        model_lora, clip_lora = comfy.sd.load_lora_for_models(model, clip, lora, strength_model, strength_clip)
        return (model_lora, clip_lora)
# 模块功能描述
NODE_DESCRIPTION = "从指定目录加载LoRA模型并应用到Stable Diffusion模型"

NODE_CLASS_MAPPINGS = {
    "LoraLoaderFromDirModelOnly": LoraLoaderFromDirModelOnly,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "LoraLoaderFromDirModelOnly": "LoRA Loader from Directory (Model Only)",
}