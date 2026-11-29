河南专升本政策问答 Agent
一个能承认自己不知道的政策问答机器人：基于 RAG 检索河南省专升本官方政策文档回答问题，用 LangGraph 编排 4 路路由、任务拆解并行和多轮记忆，在问题超出知识库范围时明确拒答，而不是让大模型编一个。

在线演示 → http://43.128.31.138:8001/

为什么做这个
通用大模型回答"专升本考哪几科"时会给出一个听起来很合理、但可能对应错省份错年份的答案。政策类问题答错的代价是考生报错名、报错志愿。

这个项目把回答范围锁死在河南专升本的官方政策上，并且把"不认识"当成一等公民：答对和承认不知道，同样重要。

核心数据
指标	数值	说明
检索 recall@5	72.7%（24/33）	块级命中，core 组按语料设计
拒答准确率	94.7%（18/19）	超范围 14/14 + 语料缺失 4/5
首字延迟	1.6s	SSE 流式，改造前 6.7s

技术栈
层	选型
向量库	Qdrant（142 块语料，BGE-M3 1024 维）
Embedding	硅基流动 BAAI/bge-m3
Rerank	硅基流动 BAAI/bge-reranker-v2-m3（high 模式）
生成	硅基流动 DeepSeek-V3
编排	LangGraph（StateGraph + Checkpoint）
持久化	SQLite（会话历史与状态快照）
服务	FastAPI + Uvicorn + SSE
部署	腾讯云香港 + Docker + systemd + Nginx
前端	原生 HTML/CSS/JS，无框架
架构
Agent 主图（v4 整合版）
代码块

ls-rag/
├── agent/
│   ├── main_agent_v4.py     整合版 LangGraph 主图（coref→route→plan/…→remember）
│   ├── router.py            4 路规则路由
│   ├── coref.py             规则式指代消解
│   ├── planner.py           任务拆解
│   ├── context_compress.py  3 种上下文压缩策略
│   └── memory_checkpoint.py W10 版记忆图（历史存档）
├── app/
│   ├── main.py              FastAPI 服务
│   ├── rag.py               检索 + 生成 + 拒答判定
│   └── search.py            BM25 / 向量 / 混合检索
├── agent_server_v4.py       Agent HTTP 服务（8001）
├── index_agent_v5.html      前端
├── docs/
│   ├── chunks/              语料（142 块）
│   ├── eval/                评估脚本与题集
│   └── KNOWN_ISSUES.md      已知问题
└── requirements.txt

