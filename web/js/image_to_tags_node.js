// Image To Tags Node - ComfyUI 前端扩展
// 功能: 动态模型列表 + 右键刷新
import { app } from "/scripts/app.js";

const DEFAULT_VLM_URL = "http://localhost:1234";

async function fetchModels(baseUrl) {
    try {
        const url = baseUrl || DEFAULT_VLM_URL;
        const resp = await fetch(
            "/image_to_tags_node/models?base_url=" + encodeURIComponent(url)
        );
        if (resp.ok) {
            const models = await resp.json();
            return models.length > 0
                ? models
                : ["(未找到模型 - 请确认 LM Studio 已启动并加载模型)"];
        }
    } catch (e) {
        console.warn("[ImageToTags Node] fetch models failed:", e);
    }
    return ["(无法连接 LM Studio)"];
}

function updateModelWidget(node, models) {
    const w = node.widgets?.find((w) => w.name === "model");
    if (!w) return;
    // model 是 COMBO 类型，更新选项列表
    const cur = w.value;
    w.options.values = models;
    if (!models.includes(cur)) w.value = models[0] || "";
    node.setDirtyCanvas(true);
}

function attachRefreshToNode(node) {
    const bu = node.widgets?.find((w) => w.name === "base_url_vlm");
    if (bu) {
        const origCb = bu.callback;
        bu.callback = function (v) {
            origCb?.call(this, v);
            fetchModels(v).then((m) => updateModelWidget(this, m));
        };
    }
}

app.registerExtension({
    name: "gasdyueer.image_to_tags",

    // 第三层保险：在节点配置阶段就加载模型列表
    async beforeRegisterNodeDef(nodeType, nodeData, app) {
        if (nodeData.name !== "LMStudioImageToTagsNode") return;

        // 保存原始 onNodeCreated
        const origOnCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const r = origOnCreated?.apply(this, arguments);

            // 节点创建后立即获取模型列表
            const bu = this.widgets?.find((w) => w.name === "base_url_vlm");
            const modelWidget = this.widgets?.find((w) => w.name === "model");

            if (modelWidget && bu) {
                // 延迟一点确保 widget 完全初始化
                setTimeout(() => {
                    fetchModels(bu.value).then((models) => {
                        updateModelWidget(this, models);
                    });
                }, 100);
            }

            attachRefreshToNode(this);
            return r;
        };
    },

    nodeCreated(node) {
        if (!["LMStudioImageToTagsNode"].includes(node.comfyClass)) return;

        // 右键菜单加刷新按钮
        const origMenu = node.getExtraMenuOptions?.bind(node);
        node.getExtraMenuOptions = function (_, options) {
            origMenu?.(_, options);
            options.unshift({
                content: "🔄 Refresh Model List",
                callback: () => {
                    const bu = this.widgets?.find((w) => w.name === "base_url_vlm");
                    fetchModels(bu?.value).then((m) => updateModelWidget(this, m));
                },
            });
        };
    },

    async loadedGraphNode(node, app) {
        if (!["LMStudioImageToTagsNode"].includes(node.comfyClass)) return;

        // 工作流加载后刷新模型列表
        await new Promise((r) => setTimeout(r, 300));
        const bu = node.widgets?.find((w) => w.name === "base_url_vlm");
        const modelWidget = node.widgets?.find((w) => w.name === "model");

        if (modelWidget && bu) {
            fetchModels(bu.value).then((models) => {
                updateModelWidget(node, models);
            });
        }

        attachRefreshToNode(node);
    },
});
