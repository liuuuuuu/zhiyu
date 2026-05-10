# 知屿 (Zhiyu) — 项目全景文档

> 最后更新: 2026-04-28

## 一、项目概述

知屿 (Zhiyu) 是一个具有**跨会话连续记忆**能力的 AI 伴侣项目。通过双层持久化存储（ChromaDB 向量检索 + SQLite 结构化备份），实现用户信息的长期保留、智能检索和自适应遗忘。

### 核心价值

- **记住你是谁**：跨会话保留用户身份、偏好、关系设定
- **越聊越懂你**：三维评分公式动态调整记忆召回优先级
- **自然遗忘**：低重要性、长时间未访问的记忆自动衰减淘汰
- **智能提取**：LLM 判断哪些信息值得记住，避免垃圾记忆
- **情感感知**：检测用户情绪，动态调整回复语气
- **主动回忆**：基于时间间隔自然提起过去的事
- **冲突处理**：矛盾信息智能更新，保持记忆一致性

## 二、技术栈

| 组件 | 技术选型 | 说明 |
|------|---------|------|
| 语言 | Python 3.11 | 主力开发语言 |
| 对话模型 | DeepSeek (OpenAI SDK 兼容) | `deepseek-chat`，32K+ 上下文 |
| Embedding | SiliconFlow BGE-M3 | 免费 1024 维向量，`Pro/BAAI/bge-m3` |
| 向量存储 | ChromaDB (PersistentClient) | 本地持久化，Cosine 相似度 |
| 关系数据库 | SQLite (SQLModel ORM) | 结构化备份 + 记忆元数据 |
| CLI 界面 | Rich | 美化终端输出、表格、面板 |
| Web UI | Gradio | 浏览器聊天界面 + 记忆管理 + 统计可视化 |
| 配置管理 | Pydantic Settings | `.env` 文件 + 环境变量 |
| 测试 | pytest | 单元测试覆盖核心模块 |

## 三、项目结构

```
f:\company\zhiyu\
├── .env                          # 环境变量（API Key 等）
├── run.py                        # 统一启动入口（CLI / Web）
├── config.py                     # 全局配置（Pydantic Settings）
├── main.py                       # CLI 主入口（交互循环 + 命令系统）
├── web.py                        # Web UI 主入口（Gradio）
├── requirements.txt              # 依赖声明
├── PROJECT_STATUS.md             # 本文档
│
├── core/                         # 编排层
│   ├── __init__.py
│   ├── prompts.py                # 公共 Prompt 加载 + Token 估算常量
│   ├── llm_client.py             # LLM 客户端（对话 + Embedding + 重试）
│   ├── context_builder.py        # 上下文构建器（messages 数组组装 + 情感注入 + 会话元信息 + 性格注入）
│   ├── memory_judge.py           # 记忆裁决器（抽取 + 过滤 + 去重 + 冲突检测 + 写入）
│   ├── summarizer.py             # 对话摘要器（旧对话压缩）
│   ├── emotion.py                # 情感感知模块（情绪检测 + 语气指导）
│   ├── personality.py            # 性格引擎（6 维动态演化 + 持久化）
│   └── scheduler.py              # 主动消息调度（久未联系提醒 + 纪念日）
│
├── memory/                       # 存储层
│   ├── __init__.py
│   ├── models.py                 # 数据模型（MemoryRecord + Engine 单例 + 轻量迁移）
│   ├── short_term.py             # 短期记忆（deque，当前会话）
│   ├── long_term.py              # 长期记忆（ChromaDB + SQLite 双层 + 主动回忆 + 冲突更新）
│   ├── conversation.py           # 对话历史持久化（会话 + 消息表）
│   └── portability.py            # 记忆可移植性（JSON 导出/导入 + 去重）
│
├── prompts/                      # Prompt 模板
│   ├── persona.txt               # AI 人格设定
│   ├── extract_info.txt          # 事实抽取指令
│   ├── score_importance.txt      # 重要性打分标准
│   ├── should_remember.txt       # 记忆判断指令
│   ├── summarize_conversation.txt # 对话摘要指令
│   ├── detect_emotion.txt        # 情感分析指令
│   └── detect_conflict.txt       # 冲突记忆检测指令
│
├── tools/                        # 工具脚本
│   └── recover_from_sqlite.py    # SQLite → ChromaDB 灾备恢复
│
├── tests/                        # 测试
│   ├── __init__.py
│   └── test_zhiyu.py             # 单元测试（44 个用例）
│
└── data/                         # 运行时数据（自动创建）
    ├── zhiyu.db                  # SQLite 数据库
    └── chroma_data/              # ChromaDB 持久化目录
```

## 四、核心架构

### 四层架构

```
┌──────────────────────────────────────────────────────┐
│  交互层 (main.py)                                     │
│  CLI 终端 · Rich 界面 · 命令系统 · 信号处理             │
├──────────────────────────────────────────────────────┤
│  编排层 (core/)                                       │
│  MemoryJudge ←→ ContextBuilder ←→ LLMClient          │
│  ConversationSummarizer · EmotionDetector             │
│  PersonalityEngine · ProactiveMessenger               │
├──────────────────────────────────────────────────────┤
│  存储层 (memory/)                                     │
│  ShortTermMemory · LongTermMemory · MemoryRecord      │
├──────────────────────────────────────────────────────┤
│  基建层 (config.py / data/)                           │
│  Settings · SQLite · ChromaDB · .env                  │
└──────────────────────────────────────────────────────┘
```

### 单轮对话数据流

```
用户输入
  │
  ▼
[0] EmotionDetector.detect(user_input)
    └── LLM 分析情绪 → EmotionState
    └── get_guidance() → 语气指导文本
  │
  ▼
[1] LongTermMemory.retrieve(user_input)
    └── LLMClient.get_embedding(query)
    └── ChromaDB.query(top_k=10)
    └── 评分公式精排 + Token 预算截取
  │
  ▼
[1.5] LongTermMemory.get_dormant_memories() ← 随机主动回忆
    └── 筛选 14 天+ 未访问且重要性 ≥ 0.6 的冷记忆
    └── 随机选一条注入到检索结果
  │
  ▼
[2] ContextBuilder.build(user_input, memories, emotion, round)
    └── 加载 persona.txt
    └── 注入情感语气指导
    └── 注入会话元信息（轮次 + 时间）
    └── 组装 system prompt (人格 + 情感 + 记忆 + 元信息)
    └── 展开 short_term 历史 → user/assistant messages
    └── 追加当前用户输入
  │
  ▼
[3] LLMClient.generate_messages_stream(messages)
    └── DeepSeek Chat API (stream=True)
    └── 指数退避重试 (max 3 次)
  │
  ▼
[4] ShortTermMemory.add_turn(user_input, reply)
  │
  ▼
[5] LongTermMemory.track_access(memory_ids)  ← 异步
  │
  ▼
[6] ConversationSummarizer.should_summarize()  ← 短期记忆达 80% 时
    └── summarize(旧对话) → write_async(summary) 到长期记忆
  │
  ▼
[7] MemoryJudge.should_trigger(user_input, round_count)
    ├── 周期触发: round_count % 5 == 0
    ├── 关键词触发: "我叫" "我喜欢" 等 10 个关键词
    └── LLM 智能触发: _llm_should_remember()
  │ (触发时)
  ▼
[8] MemoryJudge.judge_async(recent_turns)  ← 异步
    └── LLM 抽取事实 (extract_info + score_importance prompt)
    └── 过滤 (importance < 0.5 丢弃)
    └── ChromaDB 去重 (相似度 > 0.85)
    │   ├── 冲突检测 (detect_conflict prompt)
    │   │   ├── 冲突 → update_content() 更新旧记忆
    │   │   └── 非冲突 → strengthen() 强化
    │   └── 新记忆 → write() 双写
```

## 五、已完成功能

### 5.1 记忆系统 ✅

| 功能 | 状态 | 说明 |
|------|------|------|
| 双层持久化 | ✅ | ChromaDB (向量) + SQLite (结构化)，双向同步 |
| 向量检索 | ✅ | embedding → ChromaDB query → 评分排序 → Token 截取 |
| 三维评分公式 | ✅ | `score = similarity × (0.7 + time_decay + access_bonus)` |
| 记忆强化 | ✅ | 命中记忆 access_count+1，避免频繁调用的信息被遗忘 |
| 去重机制 | ✅ | 余弦相似度 > 0.85 → 强化已有而非重复写入 |
| 冲突检测 | ✅ | 相似但矛盾的记忆 → LLM 判断 → 更新旧记忆内容 |
| 记忆分类 | ✅ | 7 类: identity/preference/event/opinion/relationship/fact/summary |
| 遗忘机制 | ✅ | 衰减（30天+低访问低重要性）+ 淘汰（<0.2 或 90天+零访问） |
| 主动回忆 | ✅ | 每 8~12 轮随机从冷记忆中选一条自然提起 |
| 对话摘要 | ✅ | 短期记忆达 80% 容量时 LLM 压缩旧对话，存为 summary 类记忆 |
| 灾备恢复 | ✅ | `tools/recover_from_sqlite.py` 从 SQLite 重建 ChromaDB |
| 轻量迁移 | ✅ | 启动时自动检测旧表缺失列，ALTER TABLE ADD COLUMN |

### 5.2 智能感知 ✅

| 功能 | 状态 | 说明 |
|------|------|------|
| 情感感知 | ✅ | 8 种情绪分类，强度 0~1，动态注入语气指导 |
| 会话元信息 | ✅ | 自动注入当前轮次和日期时间 |
| 智能触发 | ✅ | 周期 + 关键词 + LLM 智能判断三重触发 |

### 5.5 界面系统 ✅

| 功能 | 状态 | 说明 |
|------|------|------|
| CLI 模式 | ✅ | Rich 终端界面，命令系统 |
| Web UI | ✅ | Gradio 四 Tab 界面（聊天/记忆/统计/历史） |
| 流式输出 | ✅ | CLI 打字机效果 + Web 实时流式 |
| 对话历史 | ✅ | SQLite 持久化，按会话分组，支持标题和回看 |
| 记忆可视化 | ✅ | 分类分布条形图 + 重要性分布 + 活跃度统计 |
| 统一入口 | ✅ | `run.py` — CLI/Web 双模式启动 |

### 5.6 高级能力 ✅

| 功能 | 状态 | 说明 |
|------|------|------|
| 记忆导出 | ✅ | JSON 格式导出全部/按分类导出，版本化格式 |
| 记忆导入 | ✅ | 自动去重、重新向量化，支持增量导入 |
| 性格动态演化 | ✅ | 6 维性格参数随互动微调，SQLite 持久化 |
| 性格注入 | ✅ | 演化参数自动注入系统提示词 |
| 定时主动消息 | ✅ | 早安/晚安/久未联系/记忆纪念日（CLI 模式） |
| 性格可视化 | ✅ | Web 统计 Tab 查看性格档案 |
| 主动消息扫描范围 | ✅ | 基于持久化用户索引回填历史用户，避免只扫描内存态活跃引擎 |
| 主动消息外部通道 | ✅ | Console / SSE / 可配置 HTTP Webhook |

### 5.3 交互系统 ✅

| 功能 | 状态 | 说明 |
|------|------|------|
| CLI 主循环 | ✅ | Rich 美化界面，Ctrl+C 优雅退出 |
| 流式输出 | ✅ | 打字机效果，逐 chunk 输出 |
| 命令系统 | ✅ | /quit, /exit, /stats, /clear, /memory |
| 记忆管理 | ✅ | /memory list, /memory search, /memory delete |
| 日志清理 | ✅ | 第三方库日志预静音（import 前），彻底拦截 posthog |
| 欢迎界面 | ✅ | Rich Panel 展示 |

### 5.4 工程质量 ✅

| 项目 | 状态 | 说明 |
|------|------|------|
| 公共模块 | ✅ | `core/prompts.py` 统一 prompt 加载和 Token 估算 |
| 配置驱动 | ✅ | Token 预算从 settings 读取，不再硬编码 |
| SQLModel 查询 | ✅ | 使用 select() 替代原始 SQL |
| 数据库迁移 | ✅ | 自动为旧表补齐新增列 |
| 单元测试 | ✅ | 21+ 个测试用例，覆盖核心模块 |

## 六、配置参数

| 配置项 | 默认值 | 说明 |
|--------|--------|------|
| `deepseek_api_key` | (必填) | DeepSeek API 密钥 |
| `base_url` | `https://api.deepseek.com` | DeepSeek API 地址 |
| `model_name` | `deepseek-chat` | 对话模型 |
| `embedding_api_key` | (复用对话 key) | Embedding 服务 API Key |
| `embedding_base_url` | (复用对话 url) | Embedding 服务地址 |
| `embedding_model_name` | `text-embedding-v3` | 向量模型 |
| `db_path` | `data/zhiyu.db` | SQLite 路径 |
| `chroma_persist_dir` | `data/chroma_data` | ChromaDB 持久化目录 |
| `short_term_max_rounds` | `20` | 短期记忆最大轮数 |
| `long_term_token_budget` | `2000` | 长期记忆 Token 预算 |
| `chroma_top_k` | `10` | 向量检索 Top-K |
| `chroma_similarity_threshold` | `0.85` | 去重/冲突检测相似度阈值 |
| `system_prompt_token_budget` | `500` | 人格设定 Token 预算 |
| `short_term_token_budget` | `4000` | 短期对话 Token 预算 |
| `user_input_token_budget` | `1000` | 用户输入安全截断 |
| `max_retries` | `3` | LLM 最大重试次数 |
| `timeout` | `30` | LLM 超时（秒） |
| `temperature` | `0.7` | 对话采样温度 |
| `write_every_n_rounds` | `5` | 每 N 轮触发记忆裁决 |
| `importance_threshold` | `0.5` | 重要性过滤阈值 |

**Token 预算总计: ~7,500 tokens**（DeepSeek 支持 32K+，利用率 ~23%）

## 七、代码统计

| 类别 | 行数 | 文件数 |
|------|------|--------|
| 核心代码 (core/) | ~1,050 | 8 |
| 存储层 (memory/) | ~930 | 5 |
| 主入口 (main.py) | ~400 | 1 |
| Web UI (web.py) | ~370 | 1 |
| 统一入口 (run.py) | ~35 | 1 |
| 配置 (config.py) | ~65 | 1 |
| Prompt 模板 (prompts/) | ~180 | 7 |
| 测试 (tests/) | ~440 | 1 |
| 工具 (tools/) | ~150 | 1 |
| **总计** | **~3,620** | **26** |

## 八、启动方式

```bash
cd f:\company\zhiyu
pip install -r requirements.txt

# CLI 模式（终端）
python run.py

# Web 模式（浏览器）
python run.py --web
# 或
python web.py
```

## 九、后续展望

### Phase 6 — 产品化与部署
- FastAPI 后端服务化（REST API + WebSocket 流式）
- 移动端适配（响应式 Web / 微信小程序）
- 多用户隔离与账户系统
- 性能优化（异步 IO、批量 Embedding）
- 生产部署（Docker + Nginx 反向代理）
- 监控与告警（日志聚合、异常追踪）
