# Danbooru Tag Searcher API 文档

基于语义匹配的 Danbooru 标签搜索引擎，支持中英双语自然语言查询、多维向量匹配、智能分词与共现关联推荐。

## 启动方式

```bash
# 独立启动 FastAPI（默认端口 8000）
uvicorn api_fastapi:app --host 0.0.0.0 --port 8000

# 通过 NiceGUI 启动（API 挂载在 /api 路径下，前端端口 1111）
python ui_nicegui.py
```

启动后可访问内置 Swagger 文档：`http://localhost:8000/docs`（独立模式）或 `http://localhost:1111/api/docs`（NiceGUI 模式）。

---

## 接口列表

### 1. `POST /search` — 语义搜索标签

根据自然语言描述（中文或英文），在 Danbooru 标签库中进行语义匹配，返回最相关的标签列表及其综合评分。

**请求体 (`SearchIn`)**

| 字段 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `query` | `string` | **必填** | 搜索词，支持中英文自然语言描述，如 `"白色水手服的女孩"` |
| `top_k` | `int` | `5` | 每个匹配层返回的最大候选数，范围 1–50 |
| `limit` | `int` | `80` | 最终返回结果总条数上限，范围 1–500 |
| `popularity_weight` | `float` | `0.15` | 热度权重（0–1），值越高越偏向高人气标签 |
| `show_nsfw` | `bool` | `true` | 是否在结果中包含 NSFW 标签 |
| `use_segmentation` | `bool` | `true` | 是否启用中文智能分词（jieba） |
| `target_layers` | `list[str]` | `["英文", "中文扩展词", "释义", "中文核心词"]` | 启用的语义匹配层 |
| `target_categories` | `list[str]` | `["General", "Character", "Copyright"]` | 返回结果的标签类型筛选 |

**匹配层说明**

| 层名 | 匹配内容 | 说明 |
|---|---|---|
| `英文` | 标签英文名 (`name`) | 如 `white_serafuku` |
| `中文扩展词` | 中文全称 (`cn_name`) | 如 `白色水手服,水手服` |
| `释义` | Wiki 释义 (`wiki`) | 标签的 Danbooru Wiki 介绍 |
| `中文核心词` | 中文核心词 (`cn_core`) | `cn_name` 的第一个分词 |

**响应体 (`SearchOut`)**

| 字段 | 类型 | 说明 |
|---|---|---|
| `tags_all` | `string` | 逗号分隔的所有推荐标签（可直接用作 Prompt） |
| `tags_sfw` | `string` | 逗号分隔的仅 SFW 推荐标签 |
| `keywords` | `list[str]` | 分词结果，即查询被拆分成的关键词列表 |
| `results` | `list[TagOut]` | 详细结果列表 |

**`TagOut` 结构**

| 字段 | 类型 | 说明 |
|---|---|---|
| `tag` | `string` | Danbooru 英文标签名 |
| `cn_name` | `string` | 中文含义（多个含义以逗号分隔） |
| `category` | `string` | 标签类型：`General` / `Character` / `Copyright` / `Artist` / `Meta` |
| `nsfw` | `string` | `"1"` 表示 NSFW，`"0"` 表示安全 |
| `final_score` | `float` | 综合评分（语义分 × (1-w) + 热度分 × w），保留 4 位小数 |
| `semantic_score` | `float` | 纯语义相似度分数 |
| `count` | `int` | 该标签在 Danbooru 的帖子数量（热度） |
| `source` | `string` | 命中该标签的查询来源（原始整句或分词关键词） |
| `layer` | `string` | 命中该标签的匹配层 |
| `wiki` | `string` | 标签的 Wiki 释义 |

**请求示例**

```json
POST /search
{
    "query": "白色水手服的女孩",
    "top_k": 5,
    "limit": 20,
    "popularity_weight": 0.15,
    "show_nsfw": false,
    "use_segmentation": true,
    "target_layers": ["英文", "中文扩展词", "释义", "中文核心词"],
    "target_categories": ["General", "Character", "Copyright"]
}
```

**响应示例**

```json
{
    "tags_all": "white_serafuku, sailor_collar, school_uniform, long_hair, skirt",
    "tags_sfw": "white_serafuku, sailor_collar, school_uniform, long_hair, skirt",
    "keywords": ["白色", "水手服", "女孩"],
    "results": [
        {
            "tag": "white_serafuku",
            "cn_name": "白色水手服",
            "category": "General",
            "nsfw": "0",
            "final_score": 0.7823,
            "semantic_score": 0.8512,
            "count": 12345,
            "source": "白色水手服的女孩",
            "layer": "中文扩展词",
            "wiki": "A white sailor suit..."
        }
    ]
}
```

**评分算法说明**

- **语义分**：基于 `BAAI/bge-m3` 模型计算的余弦相似度，低于 0.35 的结果直接过滤
- **热度分**：`log(1 + post_count) / max_log_count`，归一化到 0–1
- **综合分**：`semantic_score × (1 - popularity_weight) + popularity_score × popularity_weight`
- 最终结果需综合分 > 0.45 才会返回

---

### 2. `POST /related` — 关联标签推荐

给定一组已选标签（种子标签），基于共现表（Co-occurrence）返回相关联的标签推荐。适用于用户已选定部分标签后，发现更多相关标签。

**请求体 (`RelatedIn`)**

| 字段 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `tags` | `list[str]` | **必填** | 种子标签列表（Danbooru 英文标签名），如 `["white_serafuku", "sailor_collar"]` |
| `limit` | `int` | `50` | 返回条数上限，范围 1–200 |
| `show_nsfw` | `bool` | `true` | 是否包含 NSFW 标签 |

**响应体**：`list[RelatedTagOut]`

**`RelatedTagOut` 结构**

| 字段 | 类型 | 说明 |
|---|---|---|
| `tag` | `string` | 推荐的标签名 |
| `cn_name` | `string` | 中文含义 |
| `category` | `string` | 标签类型 |
| `nsfw` | `string` | `"1"` 为 NSFW，`"0"` 为安全 |
| `cooc_count` | `int` | 累计共现次数（与种子标签共同出现的帖子数之和） |
| `cooc_score` | `float` | 归一化共现分数（经 `post_count^0.5` 抑制高频标签后归一化到 0–1） |
| `sources` | `list[str]` | 触发该推荐的种子标签列表 |

**请求示例**

```json
POST /related
{
    "tags": ["white_serafuku", "sailor_collar"],
    "limit": 20,
    "show_nsfw": false
}
```

**响应示例**

```json
[
    {
        "tag": "pleated_skirt",
        "cn_name": "百褶裙",
        "category": "General",
        "nsfw": "0",
        "cooc_count": 8523,
        "cooc_score": 0.9234,
        "sources": ["white_serafuku"]
    },
    {
        "tag": "twintails",
        "cn_name": "双马尾",
        "category": "General",
        "nsfw": "0",
        "cooc_count": 6210,
        "cooc_score": 0.7891,
        "sources": ["white_serafuku", "sailor_collar"]
    }
]
```

**算法说明**

1. 对每个种子标签，从共现表中查找其邻居标签及共现次数
2. 将所有邻居标签的共现次数累加
3. 除以 `post_count^0.5` 进行归一化，抑制超高频标签
4. 按归一化分数降序排列，返回 Top N

---

### 3. `GET /health` — 健康检查

检查搜索引擎引擎是否已加载就绪。

**请求**：无需参数

**响应**

| 字段 | 类型 | 说明 |
|---|---|---|
| `status` | `string` | 固定为 `"ok"` |
| `loaded` | `bool` | 引擎是否已完成初始化加载 |

**响应示例**

```json
{
    "status": "ok",
    "loaded": true
}
```

---

## CLI 命令行接口

项目同时提供 CLI 模式，无需启动 Web 服务即可使用：

```bash
# 语义搜索
python cli.py search "白色水手服的女孩" --limit 10 --no-nsfw

# 关联推荐
python cli.py related "white_serafuku,sailor_collar" --limit 20 --no-nsfw --show-sources
```

### `search` 子命令

| 参数 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `query` | 位置参数 | — | 搜索词 |
| `--top-k` | int | 5 | 每层返回数量 |
| `--limit` | int | 20 | 结果上限 |
| `--weight` | float | 0.15 | 热度权重 |
| `--no-nsfw` | flag | false | 过滤 NSFW |
| `--no-seg` | flag | false | 禁用智能分词 |

### `related` 子命令

| 参数 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `tags` | 位置参数 | — | 种子标签，逗号分隔 |
| `--limit` | int | 50 | 推荐上限 |
| `--no-nsfw` | flag | false | 过滤 NSFW |
| `--show-sources` | flag | false | 显示触发来源 |

---

## 架构说明

```
┌─────────────────────────────────────────────┐
│  ui_nicegui.py  (NiceGUI 前端，端口 1111)   │
│    ↓ 挂载                                    │
│  api_fastapi.py (FastAPI，路径 /api)         │
│    ↓ 调用                                    │
│  core/engine.py  (DanbooruTagger 单例引擎)   │
│    ├── models.py  (数据结构定义)              │
│    └── counter.py (访问/搜索/复制计数器)      │
└─────────────────────────────────────────────┘
```

- **engine.py**：核心搜索引擎，加载 `BAAI/bge-m3` 模型，维护四路向量矩阵（英文/中文扩展词/释义/中文核心词），支持缓存加载与增量更新
- **models.py**：定义 `SearchRequest`、`SearchResponse`、`TagResult`、`RelatedTag` 等数据结构
- **counter.py**：基于 HuggingFace Dataset 的持久化三轨计数器（搜索次数、页面访问、复制操作）
