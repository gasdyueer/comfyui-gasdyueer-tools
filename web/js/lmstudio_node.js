// LM Studio Node - ComfyUI 前端扩展
// 功能: 动态模型列表 + 右键刷新 + 输出文本预览
import { app } from "/scripts/app.js";

const LMSTUDIO_DEFAULT = "http://localhost:1234";

async function fetchModels(baseUrl) {
    try {
        const url = baseUrl || LMSTUDIO_DEFAULT;
        const resp = await fetch(
            "/lmstudio_node/models?base_url=" + encodeURIComponent(url)
        );
        if (resp.ok) {
            const models = await resp.json();
            return models.length > 0
                ? models
                : ["(未找到模型 - 请确认 LM Studio 已启动并加载模型)"];
        }
    } catch (e) {
        console.warn("[LMStudio Node] fetch models failed:", e);
    }
    return ["(无法连接 LM Studio)"];
}

function updateModelWidget(node, models) {
    const w = node.widgets?.find((w) => w.name === "model");
    if (!w) return;
    const cur = w.value;
    w.options.values = models;
    if (!models.includes(cur)) w.value = models[0] || "";
    node.setDirtyCanvas(true);
}

function attachRefreshToNode(node) {
    // base_url 变化时自动刷新模型列表
    const bu = node.widgets?.find((w) => w.name === "base_url");
    if (bu) {
        const origCb = bu.callback;
        bu.callback = function (v) {
            origCb?.call(this, v);
            fetchModels(v).then((m) => updateModelWidget(this, m));
        };
    }
}

app.registerExtension({
    name: "gasdyueer.lmstudio",

    // 节点实例创建后触发，此时 widget 已就绪
    nodeCreated(node) {
        if (!["LMStudioChatNode", "LMStudioSimpleNode", "LMStudioVLNode"].includes(node.comfyClass)) return;

        // 初始获取模型列表
        const bu = node.widgets?.find((w) => w.name === "base_url");
        fetchModels(bu?.value).then((m) => updateModelWidget(node, m));

        // 附加 base_url 变化刷新
        attachRefreshToNode(node);

        // 右键菜单加刷新按钮
        const origMenu = node.getExtraMenuOptions?.bind(node);
        node.getExtraMenuOptions = function (_, options) {
            origMenu?.(_, options);
            options.unshift({
                content: "🔄 Refresh Model List",
                callback: () => {
                    const bu = this.widgets?.find((w) => w.name === "base_url");
                    fetchModels(bu?.value).then((m) =>
                        updateModelWidget(this, m)
                    );
                },
            });
        };
    },

    // 工作流加载完成后刷新所有 LMStudio 节点的模型列表
    async loadedGraphNode(node, app) {
        if (!["LMStudioChatNode", "LMStudioSimpleNode", "LMStudioVLNode"].includes(node.comfyClass)) return;
        await new Promise((r) => setTimeout(r, 500)); // 等待 widget 完全初始化
        const bu = node.widgets?.find((w) => w.name === "base_url");
        fetchModels(bu?.value).then((m) => updateModelWidget(node, m));
        attachRefreshToNode(node);
    },
});
