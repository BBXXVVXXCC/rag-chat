# RAG 知识库智能问答系统

基于 **DeepSeek API** + **FAISS 向量数据库** + **BGE 向量化模型** 构建的本地知识库智能问答系统，专注于**管理学知识**的精准检索与问答。

---

## 项目特点

- **混合检索引擎**：Dense 语义检索 + BM25 关键词检索 + QA 知识点检索 + RRF 融合 + Cross-Encoder 精排
- **双粒度切分**：小粒度 (600字符) + 大粒度 (1200字符) 切分，兼顾精准度与上下文完整性
- **离线运行**：embedding 模型本地加载，无需联网即可完成向量化与检索
- **多格式支持**：支持 `.md`、`.docx`、`.pdf`、`.txt` 等多种文档格式
- **中文优化**：内置繁简统一、领域词典注入、中文分词优化

---

## 技术栈

| 模块 | 技术选型 |
|------|----------|
| Web 框架 | FastAPI |
| LLM API | DeepSeek (deepseek-chat) |
| Embedding 模型 | BAAI/bge-large-zh-v1.5 (本地) |
| 向量数据库 | FAISS (本地) |
| 关键词检索 | rank-bm25 + jieba |
| 前端 | 静态 HTML (static/index.html) |

---

## 项目结构

```
rag-chat/
├── main.py              # FastAPI 入口，提供问答与管理 API
├── build_kb.py          # 知识库构建脚本
├── requirements.txt     # Python 依赖清单
├── docs/                # 知识库文档目录（放入你的文档）
├── static/              # 前端静态页面
│   └── index.html
├── src/                 # 核心模块
│   ├── config.py        # 全局配置
│   ├── main.py          # RAGPipeline 主管道
│   ├── embedding.py     # BGE 向量化
│   ├── vector_store.py  # FAISS 向量存储
│   ├── retriever.py     # 混合检索器 (HybridRetriever)
│   ├── text_splitter.py # 中文文本切分与预处理
│   ├── formatter.py     # 检索结果格式化
│   ├── qa_extractor.py  # Q&A 知识点提取
│   └── utils/           # 工具模块 (停用词等)
├── vector_store/        # FAISS 索引文件（运行后生成）
├── qa_store/            # QA 知识点存储（运行后生成）
└── output/              # 输出日志与结果（运行后生成）
```

---

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

> **说明**：`faiss-cpu` 为 CPU 版，GPU 环境可替换为 `faiss-gpu` 以获得更高性能。

### 2. 准备知识库文档

将你的文档放入 `docs/` 目录。支持的格式：

- `.md` / `.txt` — 纯文本
- `.docx` — Word 文档
- `.pdf` — PDF 文档（PyPDF2 解析）

### 3. 构建知识库

首次运行或文档更新时，需构建向量索引：

```bash
python build_kb.py
```

构建过程包含 7 个阶段：
1. 文档加载与规范化（繁简统一、去噪）
2. 双粒度切分 + chunk 级质量过滤
3. 小粒度文档向量化 + 向量清洗
4. 大粒度文档向量化 + 向量清洗
5. FAISS 索引构建与持久化
6. Q&A 知识点自动提取
7. 混合检索器初始化

构建完成后，`vector_store/`、`qa_store/`、`output/` 目录将自动生成。

### 4. 启动问答服务

```bash
python -m uvicorn main:app --host 0.0.0.0 --port 8000
```

服务启动后：
- **前端页面**：访问 http://localhost:8000
- **API 文档**：访问 http://localhost:8000/docs

> **注意**：首次启动时会自动加载/构建知识库，可能需要 30 秒到数分钟（取决于文档数量和设备性能）。

---

## API 接口

### 问答接口

```
POST /chat
```

请求体：
```json
{
  "session_id": "session-123",
  "query": "什么是 SWOT 分析？"
}
```

响应：
```json
{
  "answer": "SWOT分析是指..."
}
```

### 会话管理

| 方法 | 路径 | 说明 |
|------|------|------|
| POST | `/new_session` | 创建新会话 |
| GET | `/history/{session_id}` | 获取会话历史 |
| GET | `/sessions` | 列出所有会话 |
| DELETE | `/session/{session_id}` | 删除会话 |

### 知识库管理

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/db/stats` | 获取统计信息（chunk 数、来源文档） |
| POST | `/db/search` | 直接检索（不调用 LLM） |
| GET | `/db/chunks?limit=20&offset=0` | 浏览 chunk |
| GET | `/logs?lines=50` | 查看日志 |

---

## 配置说明

核心参数可在 [src/config.py](file:///C:/Users/Administrator/Desktop/rag-chat/src/config.py) 中调整：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `CHUNK_SIZE_SMALL` | 600 | 小粒度 chunk 字符数 |
| `CHUNK_SIZE_LARGE` | 1200 | 大粒度 chunk 字符数 |
| `DENSE_TOP_K` | 50 | 语义检索候选数 |
| `BM25_TOP_K` | 50 | BM25 检索候选数 |
| `FINAL_TOP_K` | 15 | 最终返回 chunk 数 |
| `MAX_MERGED_CONTEXT_LENGTH` | 4000 | 合并后上下文字符上限 |
| `USE_CROSS_ENCODER` | False | 是否启用 Cross-Encoder 精排（CPU 慢，建议 GPU） |

---

## 检索原理

```
用户查询
   │
   ├──► 查询扩展（同义词、领域术语、问题类型）
   │
   ├──► 小粒度 Dense 检索 (FAISS, 1024维)
   │    └──► 前 50 条候选
   │
   ├──► 大粒度 Dense 检索 (FAISS, 1024维)
   │    └──► 前 50 条候选
   │
   ├──► BM25 关键词检索 (jieba 分词)
   │    └──► 前 50 条候选
   │
   ├──► Q&A 知识库检索
   │    └──► 前 15 条候选
   │
   ├──► RRF 融合排序 (Reciprocal Rank Fusion)
   │
   ├──► 同来源去重 (MAX_CHUNKS_PER_DOC = 5)
   │
   ├──► MMR 多样性重排
   │
   ├──► Cross-Encoder 精排 (可选, GPU 推荐)
   │
   └──► 合并相邻 chunk → 构建上下文
          │
          ▼
   送入 DeepSeek LLM 生成回答
```

---

## 常见问题

**Q: 首次启动很慢？**
A: 首次启动会加载 BGE embedding 模型并构建向量索引，文档越多耗时越长。构建完成后，后续启动会加载缓存，速度显著提升。

**Q: 如何更换 embedding 模型？**
A: 修改 [src/config.py](file:///C:/Users/Administrator/Desktop/rag-chat/src/config.py) 中的 `EMBEDDING_MODEL_NAME` 和 `EMBEDDING_LOCAL_PATH`。

**Q: 如何更新知识库？**
A: 向 `docs/` 中添加/替换文档后，重新运行 `python build_kb.py` 即可重建索引。

**Q: 回答不够准确怎么办？**
A: 可以尝试：① 调整 `FINAL_TOP_K`（默认15）扩大检索范围；② 启用 `USE_CROSS_ENCODER` 精排（需 GPU）；③ 检查文档内容质量。

---

## 文件说明

- [main.py](file:///C:/Users/Administrator/Desktop/rag-chat/main.py) — FastAPI 服务入口
- [build_kb.py](file:///C:/Users/Administrator/Desktop/rag-chat/build_kb.py) — 知识库构建脚本
- [requirements.txt](file:///C:/Users/Administrator/Desktop/rag-chat/requirements.txt) — 依赖列表
- [src/main.py](file:///C:/Users/Administrator/Desktop/rag-chat/src/main.py) — RAGPipeline 管道核心
- [src/config.py](file:///C:/Users/Administrator/Desktop/rag-chat/src/config.py) — 配置
- [src/retriever.py](file:///C:/Users/Administrator/Desktop/rag-chat/src/retriever.py) — 混合检索器
- [src/embedding.py](file:///C:/Users/Administrator/Desktop/rag-chat/src/embedding.py) — 向量化模型
- [src/vector_store.py](file:///C:/Users/Administrator/Desktop/rag-chat/src/vector_store.py) — FAISS 向量存储
