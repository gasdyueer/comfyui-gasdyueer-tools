class NLDetectFilter:
    """
    自然语言检测过滤器节点
    检测并过滤掉包含自然语言文本的行
    """

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "text": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                    }
                ),
                "nl_tole": (
                    "INT",
                    {
                        "default": 50,
                        "min": 1,
                        "max": 1000,
                        "step": 1,
                        "display": "自然语言阈值（字符数）"
                    }
                ),
            }
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("filtered_text", "nl_text")
    CATEGORY = "Gasdyueer/Text"
    FUNCTION = "filter_nl_text"

    def filter_nl_text(self, text, nl_tole):
        """
        过滤掉包含自然语言的行

        Args:
            text: 输入的文本字符串
            nl_tole: 自然语言判断阈值（字符数）

        Returns:
            tuple: (filtered_text, nl_text)
            - filtered_text: 过滤后的文本字符串（不包含自然语言的行）
            - nl_text: 所有包含自然语言的行的合并内容
        """
        if not text or not text.strip():
            return ("", "")

        lines = text.split('\n')
        filtered_lines = []
        nl_lines = []

        for line in lines:
            # 预处理：中文逗号替换为英文逗号
            processed_line = line.replace('，', ',')

            # 如果行是空的，保留到过滤结果中
            if not processed_line.strip():
                filtered_lines.append(line)  # 保留原行，保持格式
                continue

            # 分割行，检查每段的长度
            segments = processed_line.split(',')
            is_nl = False

            for segment in segments:
                segment = segment.strip()
                # 如果某个段的长度超过阈值，认为是自然语言
                if len(segment) > nl_tole:
                    is_nl = True
                    break

            # 根据检测结果分类处理
            if is_nl:
                nl_lines.append(line)  # 保留原行，保持中文标点
            else:
                filtered_lines.append(line)  # 保留原行，保持中文标点

        # 重新组合文本
        filtered_result = '\n'.join(filtered_lines)
        nl_result = '\n'.join(nl_lines)

        return (filtered_result, nl_result)


# 模块功能描述
NODE_DESCRIPTION = "自然语言检测过滤器，通过字符阈值检测并过滤包含自然语言的文本行"

# 注册节点
NODE_CLASS_MAPPINGS = {
    "NLDetectFilter": NLDetectFilter
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "NLDetectFilter": "自然语言检测过滤器"
}