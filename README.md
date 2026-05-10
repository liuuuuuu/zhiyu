# 知屿 Zhiyu

> 具有跨会话连续记忆的 AI 伴侣系统 — 记住你是谁，越聊越懂你。

知屿 (Zhiyu) 是一个完整的 AI 伴侣系统，核心研究命题是：**如何让 AI 真正"记住"用户**。它将记忆系统拆解为一组可验证的工程问题：存储、检索、去重、纠错、遗忘、降级、复现，并在一个可运行系统中完整实现。

## 核心能力

| 能力 | 说明 |
|------|------|
| 跨会话记忆 | ChromaDB 向量检索 + SQLite 结构化备份，双层持久化 |
| 智能排序 | `score = similarity × (0.7 + time_decay + access_bonus)` 三维召回公式 |
| 冲突处理 | 相似但矛盾的信息自动检测冲突，智能更新而非重复新增 |
| 自然遗忘 | 低重要性 + 长时间未访问的记忆自动衰减淘汰 |
| 情感感知 | 8 种情绪检测，动态注入语气指导，影响回复风格 |
| 主动回忆 | 基于时间间隔自然提起过去的冷记忆 |
| 性格演化 | 6 维性格参数随互动微调，持久化到 SQLite |
| 纠错机制 | 用户纠正过的记忆自动更新，旧版本不会被永久保留 |
| 降级路径 | 3 级降级策略（缓存 → 关键词 → 最近项），外部服务故障时仍可工作 |
| 记忆可移植 | JSON 格式导出/导入，支持增量导入与自动去重 |

## 系统架构

```
┌───────────────────────────────────────────────────────┐
│  交互层 — CLI (Rich) · Web (Gradio) · API (FastAPI)  │
├───────────────────────────────────────────────────────┤
│  编排层 — Pipeline · Engine · MemoryJudge · Judge ·  │
│           EmotionDetector · PersonalityEngine ·       │
│           ContextBuilder · Summarizer                 │
├───────────────────────────────────────────────────────┤
│  存储层 — LongTermMemory · ShortTermMemory · Graph · │
│           ConversationStore · EmbeddingGuard           │
├───────────────────────────────────────────────────────┤
│  基建层 — SQLite · ChromaDB · Provider · .env         │
└───────────────────────────────────────────────────────┘
```

### 单轮对话数据流

```
用户输入
  → [情绪检测] EmotionDetector.detect() → 8种情绪 + 语气指导
  → [纠错检测] MemoryCorrector.detect_correction_intent()
  → [记忆检索] LongTermMemory.retrieve() → 向量搜索 + 评分 + 预算截取
  → [主动回忆] 随机冷记忆注入（每 8-12 轮）
  → [上下文构建] ContextBuilder.build() → persona + 记忆 + 情感 + 历史
  → [LLM 生成] LLMClient.generate_messages_stream() → 流式输出
  → [短期存储] ShortTermMemory.add_turn()
  → [记忆裁决] MemoryJudge.judge_async() → 抽取 → 过滤 → 去重 → 冲突 → 写入
```

## 技术栈

| 组件 | 技术选型 |
|------|---------|
| 语言 | Python 3.11 |
| LLM 提供者 | DeepSeek / OpenAI / Ollama（可插拔 Provider 系统） |
| Embedding | SiliconFlow BGE-M3 (1024维) |
| 向量存储 | ChromaDB (PersistentClient, Cosine 相似度) |
| 关系数据库 | SQLite (SQLModel ORM) |
| CLI 界面 | Rich + prompt_toolkit |
| Web UI | Gradio 四 Tab 界面 |
| API 服务 | FastAPI + SSE 流式 + WebSocket |
| 配置 | Pydantic Settings + .env |
| 任务调度 | APScheduler（主动消息系统） |
| 测试 | pytest（30+ 测试文件） |

## 项目结构

```
zhiyu/
├── run.py                  # 统一入口：CLI / --web / --api
├── config.py               # 全局配置 (Pydantic Settings)
├── main.py                 # CLI 交互循环
├── web.py                  # Gradio Web UI
├── api.py                  # FastAPI REST + SSE + WebSocket
├── web_runtime.py          # Web 运行时
│
├── core/                   # 编排层
│   ├── engine.py           # ChatEngine 中心管线
│   ├── pipeline.py         # Pipeline 编排
│   ├── pipeline_steps.py   # Pipeline 步骤定义
│   ├── container.py        # IoC 容器
│   ├── services.py         # 服务注册
│   ├── llm_client.py       # LLM 客户端（对话 + Embedding + 重试）
│   ├── context_builder.py  # 上下文构建器
│   ├── memory_judge.py     # 记忆裁决（抽取/过滤/去重/冲突/写入）
│   ├── personality.py      # 6维性格引擎
│   ├── emotion.py          # 8种情绪检测
│   ├── emotion_tracker.py  # 情绪趋势追踪
│   ├── emotion_trends.py   # 情绪趋势分析
│   ├── topic_tracker.py    # 话题检测与追踪
│   ├── summarizer.py       # 对话摘要压缩
│   ├── conversation_depth.py # 对话深度评估
│   ├── timeline.py         # 关系时间线可视化
│   ├── identifiers.py      # 用户 ID 规范化
│   ├── prompts.py          # Prompt 加载与 Token 估算
│   ├── startup_checks.py   # 启动自检
│   ├── file_parser.py      # 文件解析（txt/md/csv/json/pdf/docx/xlsx）
│   ├── file_grounding.py   # 基于文件的证据问答
│   ├── scheduler.py        # CLI 模式主动消息调度
│   ├── proactive/          # 主动消息系统（API 模式）
│   │   ├── manager.py      # ProactiveManager 生命周期
│   │   ├── base_trigger.py # 触发器 ABC
│   │   ├── cost_control.py # 每日 LLM 预算
│   │   ├── message_queue.py # 内存 + SQLite 消息队列
│   │   └── triggers/       # 8 种触发器
│   └── channels/           # 消息递送通道
│       ├── console_channel.py  # 终端输出
│       ├── sse_channel.py      # SSE 推送
│       ├── ws_channel.py       # WebSocket 推送
│       └── webhook_channel.py  # HTTP Webhook
│
├── providers/              # LLM Provider 可插拔系统
│   ├── base.py             # Provider ABC
│   ├── deepseek.py         # DeepSeek Provider
│   ├── openai.py           # OpenAI Provider
│   ├── ollama.py           # Ollama Provider
│   ├── registry.py         # Provider 注册表
│   ├── router.py           # Provider 路由
│   └── retry.py            # 重试策略
│
├── configs/                # 分层配置模块
│   ├── llm_config.py       # LLM 配置
│   ├── embedding_config.py # Embedding 配置
│   ├── memory_config.py    # 记忆系统配置
│   ├── proactive_config.py # 主动消息配置
│   ├── file_config.py      # 文件处理配置
│   └── loaders.py          # 配置加载器
│
├── memory/                 # 存储层
│   ├── models.py           # SQLModel 数据模型
│   ├── short_term.py       # 短期记忆（deque, 20轮）
│   ├── long_term.py        # 长期记忆（ChromaDB + SQLite）
│   ├── conversation.py     # 对话历史持久化
│   ├── graph.py            # 记忆关系图谱
│   ├── correction.py       # 用户纠错检测
│   ├── embedding_guard.py  # 3级Embedding降级
│   └── portability.py      # 记忆导出/导入
│
├── tools/                  # 工具与评估
│   ├── eval_memory.py      # 记忆检索评估
│   ├── recover_from_sqlite.py # 灾备恢复
│   ├── reindex_pending.py  # 重建索引
│   ├── file_tools.py       # 文件工具集
│   └── web_search_tool.py  # 网页搜索工具
│
├── prompts/                # LLM Prompt 模板
├── tests/                  # 测试（30+ 文件）
└── docs/                   # 文档
```

## 快速开始

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 配置环境变量
cp .env.example .env
# 编辑 .env 填写 DEEPSEEK_API_KEY 等

# 3. 启动
python run.py              # CLI 模式（终端）
python run.py --web        # Web 模式（Gradio）
python run.py --api        # API 模式（FastAPI on :8000）

# 4. 运行测试
python -m pytest tests/ -v
```

## 三种运行模式

| 模式 | 命令 | 接口 | 适用场景 |
|------|------|------|---------|
| CLI | `python run.py` | prompt_toolkit + Rich | 本地交互，全功能 |
| Web | `python run.py --web` | Gradio 四 Tab | 浏览器体验 |
| API | `python run.py --api` | FastAPI REST + SSE + WebSocket | 服务化集成 |

## 记忆系统设计

### 7 种记忆类型

`identity` · `preference` · `event` · `opinion` · `relationship` · `fact` · `summary`

### 三维召回公式

```
score = similarity × (0.7 + time_decay + access_bonus)

time_decay  = 0.3 × exp(-days_since_access / 30)
access_bonus = 0.15 × sigmoid(access_count / 3 - 1.5)
```

### 记忆生命周期

```
抽取 → 重要性评分 → 去重(cosine>0.85) → 冲突检测 → 写入/更新/强化 → 衰减 → 淘汰
```

### 3 级降级策略

| 等级 | 策略 | 触发条件 |
|------|------|---------|
| Normal | 向量检索 | API 正常 |
| L1 | Embedding 缓存 | API 超时 >3s |
| L2 | 关键词匹配 (SQL LIKE) | 连续 3 次失败 |
| L3 | 最近项 (时间排序) | 关键词也失败 |

## 配置要点

核心配置在 `.env` 文件中，关键参数：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `SHORT_TERM_MAX_ROUNDS` | 20 | 短期记忆轮数 |
| `LONG_TERM_TOKEN_BUDGET` | 2000 | 长期记忆 Token 预算 |
| `CHROMA_TOP_K` | 10 | 向量检索 Top-K |
| `CHROMA_SIMILARITY_THRESHOLD` | 0.85 | 去重/冲突相似度阈值 |
| `WRITE_EVERY_N_ROUNDS` | 5 | 记忆裁决触发间隔 |
| `IMPORTANCE_THRESHOLD` | 0.5 | 记忆重要性过滤阈值 |

## 研究证明

本仓库不只是一个聊天壳子，而是完整实现了 AI 长期记忆的研究命题。详见：
- [研究证明说明](docs/RESEARCH_PROOF.md) — 设计原理与证据映射
- [项目全景文档](PROJECT_STATUS.md) — 完整功能清单与状态

### 关键设计决策

- 所有长期记忆写入为**异步**操作（ThreadPoolExecutor）
- 记忆冲突检测：相似度 >0.85 时由 LLM 判定是冲突（更新）还是强化（加强）
- 记忆淘汰：重要性 <0.2 或 90天+零访问的记忆在启动时自动清理
- ChatEngine 按用户实例化（以标准化 user_id 为键）
- 主动消息系统有 CLI 和 API 两套并行实现

## 公开仓库注意事项

- `.env`、`data/`、`*.db` 已通过 `.gitignore` 排除
- 保留 `.env.example` 供他人复现
- 演示建议：录制约 1 分钟连续对话演示（记住 → 纠正 → 再次提起）
