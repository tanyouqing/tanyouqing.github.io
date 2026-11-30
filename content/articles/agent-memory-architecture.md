---
title: "Agent Memory Architecture：记忆分层、分类隔离、检索与演化"
date: "2026-11-30"
description: "对照 Claude Code、OpenViking 与 Hermes × Hindsight，梳理 Agent 记忆的组织、隔离、检索和写入演化机制。"
tags: ["Agent"]
category: "笔记"
---


> 研究对象：Claude Code、OpenViking、Hermes Agent × Hindsight  
> 核心主题：Memory Hierarchy、Memory Taxonomy & Isolation、Memory Retrieval、Memory Lifecycle  
> 研究方向：Agent Engineering / Context Engineering / Agent Harness

> **核心认识**
> Claude Code 强调 Agent 自主管理记忆；OpenViking 强调上下文的统一组织和多粒度访问；Hindsight 强调从历史事实中持续归纳知识，并利用语义、实体与时间关系进行检索和推理。三者的分层依据并不相同：分别侧重访问成本、信息粒度和知识抽象。


## 00. Agent Memory 概述

### 0.1 什么是 Agent Memory？

大语言模型具有有限的上下文窗口，并且通常不会因为一次任务交互而直接更新模型参数。因此，Agent 需要借助外部记忆系统，将过去的交互、知识、经验和任务状态进行持久化，并在未来需要时重新引入模型上下文。

**Agent Memory 是一种对历史交互、环境知识、用户信息和执行经验进行持久化、组织、检索及动态更新，从而支持 Agent 跨时间、跨任务和跨会话连续运行的外部知识管理机制。**

Memory 不等同于数据库，也不等同于 RAG。完整的记忆系统至少需要解决以下四类问题：

| 核心问题 | 技术模块 |
| --- | --- |
| 如何组织和表达记忆？ | Memory Hierarchy |
| 记忆是什么、属于谁、谁可以使用？ | Memory Taxonomy & Isolation |
| 如何找到并使用相关记忆？ | Memory Retrieval |
| 如何形成、更新、归纳和淘汰记忆？ | Memory Lifecycle |

完整的记忆生命周期：

![记忆架构流程图 1](/images/agent-memory-architecture/diagram-1.svg)

记忆系统的目标不是保存尽可能多的信息，而是以合理的计算成本和上下文开销，向 Agent 提供准确、有效且符合任务需求的知识。

### 0.2 Memory 与 Context Engineering 的关系

Memory 是 Agent 可以访问的持久化信息集合；Context 是当前一次模型推理实际能够看到的信息集合。

Memory 可以远大于上下文窗口，而 Context Engineering 负责从记忆、指令、工具、环境和历史交互中选择合适的信息，构建当前推理所需的上下文。

$$
C_t=\mathcal{A}(S,U_t,H_t,M_t,T_t,E_t)
$$

| 符号 | 含义 |
| --- | --- |
| $C_t$ | 当前模型推理上下文 |
| $S$ | 系统指令和行为约束 |
| $U_t$ | 当前用户输入 |
| $H_t$ | 当前会话历史 |
| $M_t$ | 检索或预加载的长期记忆 |
| $T_t$ | 工具定义及执行结果 |
| $E_t$ | 当前环境信息 |
| $\mathcal{A}$ | 上下文组装策略 |

Memory 解决长期保存与复用问题，Context Engineering 解决如何让模型在正确的时间获得正确的信息。

### 0.3 三种代表性记忆架构

| 系统 | 定位 | 核心思想 |
| --- | --- | --- |
| Claude Code | Coding Agent Harness | Agent 自主管理文件记忆 |
| OpenViking | Context Database | 文件系统式上下文组织与语义检索 |
| Hermes + Hindsight | Agent Harness + External Memory Provider | 结构化事实、关联检索与持续知识归纳 |

Claude Code 和 Hermes 属于 Agent Harness；OpenViking 和 Hindsight 更接近可以被不同 Agent 接入的外部记忆基础设施。Hermes 自带记忆功能，Hindsight 是其支持的外部 Provider 之一，并非 Hermes 唯一的记忆方案。本文比较的是记忆设计模式，而非整个产品功能。

---

## 01. 记忆的分层设计（Memory Hierarchy）

### 1.1 为什么需要记忆分层？

Agent 长期运行时，记忆规模持续增长。例如科研 Agent 可能具有用户长期研究方向、数百次历史任务、数千篇论文、历史实验结果、技术决策以及已经验证的工作流程。它们具有不同的访问频率、重要程度、抽象粒度和使用场景，不适合完全相同的加载策略。

| 问题 | 设计目标 |
| --- | --- |
| 上下文容量有限 | 控制进入模型的 Token 数量 |
| 记忆规模持续增长 | 支持可扩展的信息检索 |
| 原始信息存在冗余 | 提取高价值知识 |
| 高层知识可能失真 | 保留底层信息和证据 |

**访问层级、信息粒度层级和知识抽象层级，是三种不同的分层设计。**

### 1.2 Claude Code：基于访问成本的分层

<h4 id="12-claude-code基于访问成本的分层-存储结构">存储结构</h4>

Claude Code 的 Auto Memory 采用文本索引与详细记忆分离的设计。

```text
~/.claude/projects/<project>/
├── memory/
│   ├── MEMORY.md
│   ├── user_background.md
│   ├── feedback_testing.md
│   ├── project_decisions.md
│   └── reference_documents.md
├── session-001.jsonl
└── session-002.jsonl
```

`MEMORY.md` 是由 Claude 自主管理的记忆入口，例如：

```markdown
# Memory Index

- [User Background](user_background.md)：用户熟悉 Python，正在学习 Agent 开发。
- [Testing Feedback](feedback_testing.md)：集成测试必须使用真实数据库。
- [Architecture Decisions](project_decisions.md)：项目技术选型与决策原因。
- [References](reference_documents.md)：项目相关技术资料的位置。
```

详细记忆存储在独立的 Markdown 文件中。例如 `feedback_testing.md`：

```markdown
---
name: Integration Testing
type: feedback
description: 集成测试必须使用真实数据库
---

用户要求数据库集成测试必须使用真实数据库。

Why: 过去的 Mock 测试未能发现真实环境中的连接问题。

How to apply: 修改数据库功能后，执行真实数据库集成测试，
而不是只验证模拟对象。
```

文件名和内容为概念示例。

<h4 id="12-claude-code基于访问成本的分层-加载机制">加载机制</h4>

根据此前调研所依据的 [Claude Code Memory 文档](https://code.claude.com/docs/en/memory)，启用 Auto Memory 时，新会话自动加载 `MEMORY.md` 的前 200 行或 25 KB，以先达到的限制为准。其他主题文件按需读取。

```text
Session Start
    ↓
加载 MEMORY.md
    ↓
LLM 获知有哪些记忆
    ↓
根据任务选择文件
    ↓
读取详细记忆
```

| 层级 | 内容 | 职责 |
| --- | --- | --- |
| Index Layer | MEMORY.md | 记忆导航 |
| Content Layer | Topic Files | 具体事实与经验 |
| Raw History Layer | Session JSONL | 原始交互回溯 |

核心是 Progressive Disclosure（渐进式披露）。Claude Code 的分层主要解决记忆访问成本问题，而非对记忆内容进行多次知识归纳。

<h4 id="12-claude-code基于访问成本的分层-优势与局限">优势与局限</h4>

默认 Auto Memory 无须维护独立的 Embedding 服务及向量索引。LLM 可以直接理解索引，选择相关文件。然而索引规模受到上下文窗口限制，记忆数量增大时需要压缩、合并和清理索引，否则可能遗漏相关记忆。适合低冗余、高价值的项目级记忆。

### 1.3 OpenViking：基于信息粒度的分层

OpenViking 将记忆、资源和技能统一组织在虚拟文件系统 VikingFS 中，通过 `viking://` URI 寻址。其核心分层为 L0、L1、L2。

| 层级 | 名称 | 存储形式 | 默认生成长度（此前调研版本） |
| --- | --- | --- | --- |
| L0 | Abstract | `.abstract.md` | 256 字符 |
| L1 | Overview | `.overview.md` | 4,000 字符 |
| L2 | Detail | 原始文件及子目录 | 无统一上限 |

长度单位为字符而非 Token。L0 和 L1 通常是目录级语义描述，并不是每个普通文件都分别生成三个物理文件。参见 [Context Layers](https://docs.openviking.ai/en/concepts/03-context-layers)。

<h4 id="13-openviking基于信息粒度的分层-文件系统结构">文件系统结构</h4>

```text
viking://resources/agent/
├── .abstract.md            # L0
├── .overview.md            # L1
├── memory/
│   ├── .abstract.md        # L0
│   ├── .overview.md        # L1
│   ├── openviking.md       # L2
│   ├── hindsight.md        # L2
│   └── claude-code.md      # L2
└── planning/
    ├── .abstract.md
    ├── .overview.md
    ├── react.md
    └── tree-of-thought.md
```

L0 示例：介绍 Agent 长期记忆、记忆提取、记忆检索与知识演化相关技术。

L1 示例：列出 Claude Code 的文件索引、OpenViking 的分层上下文、Hindsight 的事实提取与知识归纳，并提供文件导航。

L2：具体技术文档、数据结构、算法、源码与实验结果。

<h4 id="13-openviking基于信息粒度的分层-自底向上的语义构建">自底向上的语义构建</h4>

```text
L2 File A → File Summary A ─┐
L2 File B → File Summary B ─┼→ Directory Summary → L1 / L0
L2 File C → File Summary C ─┘
```

普通资源目录的文件描述和子目录摘要参与生成上层语义描述。部分结构化记忆目录也可以基于记忆字段渲染概览，不一定需要每次重新调用 LLM。

<h4 id="13-openviking基于信息粒度的分层-分层存储不等于分层检索">分层存储不等于分层检索</h4>

早期 OpenViking 采用递归目录检索：Query → 选择相关目录 → 递归搜索子目录 → 定位文件。

此前调研的较新版本采用全局向量检索，未设置 Level Filter 时，文本查询可以直接召回 L0、L1、L2，不必先命中父目录。参见 [Retrieval Mechanism](https://docs.openviking.ai/en/concepts/07-retrieval)。

![记忆架构流程图 2](/images/agent-memory-architecture/diagram-2.svg)

这种变化降低了因父目录摘要不准确而遗漏相关子文件的风险，但引入了不同语义粒度之间的竞争问题。

<h4 id="13-openviking基于信息粒度的分层-l0-的真实价值导航而非完整答案">L0 的真实价值：导航而非完整答案</h4>

L0 只有一句或几句话时，主要用于告诉 Agent 相关信息在哪里。它不能天然提供足够的技术证据。

| 检索结果 | 语义相关性（示例） | 答案充分性（示例） |
| --- | ---: | ---: |
| L0：Agent 记忆更新技术 | 0.96 | 0.10 |
| L1：记忆更新机制概览 | 0.92 | 0.45 |
| L2：MemoryUpdater 源码 | 0.88 | 0.95 |

示例分数并非实际测量结果。

$$
\text{Relevance}\neq\text{Answer Sufficiency}
$$

如果 Agent 只将 L0 注入 Prompt 而不继续下钻，其导航价值没有得到利用。普通检索与后续文件读取是不同操作；服务端上下文组装模式也不意味着自动展开整个目录子树。

可以考虑以下扩展设计：

```text
Navigation Retrieval → L0 / L1 → 定位目录
Evidence Retrieval   → L2      → 召回具体证据
Evidence Sufficiency Check     → 判断证据是否充分
```

不必建立两套物理向量库，只需要按 Level 进行逻辑过滤和召回预算分配。这是改进建议，并非默认实现。

### 1.4 Hermes + Hindsight：基于知识抽象的分层

<h4 id="14-hermes--hindsight基于知识抽象的分层-hermes-的-core-memory">Hermes 的 Core Memory</h4>

```text
~/.hermes/
├── memories/
│   ├── USER.md
│   └── MEMORY.md
├── state.db
├── SOUL.md
└── skills/
```

| 文件 | 作用 |
| --- | --- |
| USER.md | 用户画像、长期偏好 |
| MEMORY.md | Agent 掌握的高价值事实与经验 |
| state.db | 原始会话记录 |
| SOUL.md | 身份及行为风格 |
| skills/ | 可复用执行流程 |

此前调研版本中，`MEMORY.md` 默认容量为 2,200 字符，`USER.md` 为 1,375 字符，可配置。与 Claude Code 的记忆索引不同，Hermes 的这两个文件主要直接保存高价值知识。参见 [Hermes Persistent Memory](https://hermes-agent.nousresearch.com/docs/user-guide/features/memory)。

<h4 id="14-hermes--hindsight基于知识抽象的分层-hindsight-的认知记忆层">Hindsight 的认知记忆层</h4>

![记忆架构流程图 3](/images/agent-memory-architecture/diagram-3.svg)

这是概念性的知识抽象关系，并非所有记忆必须逐级转换。

| 层级 | 内容 | 作用 |
| --- | --- | --- |
| Raw Data | 对话、文档 | 保留信息来源 |
| Narrative Facts | 结构化自然语言事实 | 自包含、可检索的知识 |
| Observations | 根据事实形成的归纳知识 | 去冗余与知识整合 |
| Mental Models | 针对特定问题维护的综合认知 | 支持高层决策 |

<h4 id="14-hermes--hindsight基于知识抽象的分层-narrative-facts">Narrative Facts</h4>

Hindsight 不仅能切分文本，还能利用 LLM 提取包含主体、事件、原因和条件的叙事事实。

```text
原始对话：
我们之前考虑用 Redis，但现在项目规模太小，暂时不需要。
以后并发增加了再考虑。

Narrative Fact：
用户决定暂不为当前项目引入 Redis，原因是项目规模较小。
未来将根据并发需求重新评估缓存架构。
```

这种表示通常比孤立的实体三元组更有上下文。

<h4 id="14-hermes--hindsight基于知识抽象的分层-observations">Observations</h4>

```text
Fact 1：用户暂不引入 Redis。
Fact 2：用户不希望过早采用微服务。
Fact 3：用户希望减少基础设施维护成本。
Fact 4：用户要求先进行性能测试，再扩展架构。

Observation：
用户偏好渐进式系统架构设计。在项目早期优先控制基础设施复杂度，
通过实际性能指标判断是否需要引入新组件。
```

Observation 与支持它的事实保持来源关联，参见 [Observations](https://hindsight.vectorize.io/developer/observations)。

<h4 id="14-hermes--hindsight基于知识抽象的分层-mental-models">Mental Models</h4>

Mental Model 围绕特定问题生成并维护综合知识，例如：

```yaml
name: User Architecture Preferences
query: 用户在进行 Agent 系统架构设计时主要遵循哪些原则？
content: >
  用户倾向于渐进式架构，优先采用成熟、低维护成本的技术，
  依据真实实验和性能数据进行扩展，避免过早引入复杂基础设施。
```

它不是普通 Fact 类型，也不等同于目录摘要。

<h4 id="14-hermes--hindsight基于知识抽象的分层-三种高层表示的本质差异">三种高层表示的本质差异</h4>

| 表示 | 示例 | 职责 |
| --- | --- | --- |
| Claude Code Index | 用户架构偏好，详见 architecture.md | 文件访问导航 |
| OpenViking L0 | 本目录包含用户技术偏好与架构决策 | 主题与目录导航 |
| Hindsight Observation | 用户偏好低复杂度架构，依据性能指标引入新组件 | 可直接利用的归纳知识 |

OpenViking L0 主要回答“这里包含什么知识？”，Hindsight Observation 主要回答“根据已有事实，我们已经知道了什么？”。

### 1.5 原始记忆与提炼记忆

| 系统 | 原始记录 | 提炼记忆 |
| --- | --- | --- |
| Claude Code | Session JSONL | Markdown Auto Memory |
| OpenViking | Session JSONL | 分类记忆文件 |
| Hermes | SQLite 会话数据库 | USER.md、MEMORY.md |
| Hindsight | 接收的文档与文本块 | Facts、Observations |

原始记录提供保真能力，提炼记忆提供使用效率。只保存提炼记忆，一旦抽取遗漏就可能无法恢复；只保存原始记录，则每次需要重新搜索和归纳大量信息。

理想的证据溯源链：

```text
Mental Model
    ↓
Observation
    ↓
Source Facts
    ↓
Chunks
    ↓
Documents / Sessions
    ↓
Original Messages
```

Hindsight 支持事实、归纳知识和文档关联，但是否能进一步定位 Hermes 本地 Session 的某条消息，取决于集成层保存的来源标识。Hindsight 接收的是插件实际提交的内容，不保证是本地完整会话数据库的镜像。

### 1.6 分层架构对比

| 维度 | Claude Code | OpenViking | Hindsight |
| --- | --- | --- | --- |
| 分层本质 | 访问成本 | 信息粒度 | 知识抽象 |
| 高层表示 | 记忆索引 | 目录摘要 | 综合认知 |
| 低层表示 | 详细记忆 | 完整文件 | 事实与原始内容 |
| 高层直接支持回答 | 部分可以 | 通常用于导航 | 通常可以 |
| 设计目标 | 降低加载成本 | 统一上下文组织 | 知识归纳与复用 |
| 主要风险 | 索引容量限制 | 摘要与正文竞争 | 归纳失真与错误传播 |

> **本章结论**
> 记忆分层不应只按照文本长度划分，还需要明确每个层级的职责、访问方式、抽象过程及证据关系。

---

## 02. 记忆的分类与隔离（Memory Taxonomy & Isolation）

**记忆分类决定一条信息是什么，记忆隔离决定它属于谁、谁可以访问、谁可以修改。**

```yaml
memory_type: feedback
user_id: user_001
agent_id: researcher
project_id: auto_survey
visibility: private
```

`memory_type` 是语义维度；用户、Agent、项目、可见性属于身份、所有权及授权维度。

### 2.1 经典 Agent 记忆分类

| 记忆类型 | 英文名称 | 职责 |
| --- | --- | --- |
| 工作记忆 | Working Memory | 当前任务、近期对话、工具结果和进度 |
| 情景记忆 | Episodic Memory | 历史事件、任务案例、执行轨迹 |
| 语义记忆 | Semantic Memory | 事实、概念、知识、用户偏好 |
| 程序性记忆 | Procedural Memory | 技能、经验、执行方法 |

Working Memory 与 Context Window 密切相关，但不必全部驻留窗口，也可以由 Harness 在外部维护状态。Claude Code 的 Compaction 就是工作记忆管理机制之一。

Episodic Memory 回答“过去发生了什么”，Semantic Memory 回答“我们知道什么”，Procedural Memory 回答“这类任务如何完成”。原始任务案例属于情景记忆，从案例中归纳的工作方法则更接近程序性记忆。

### 2.2 Claude Code 的记忆分类

| 类型 | 主要内容 | 示例 |
| --- | --- | --- |
| User | 用户身份、能力、偏好 | 用户熟悉 Python，不熟悉 Rust |
| Feedback | 用户纠正、认可的方法 | 集成测试必须使用真实数据库 |
| Project | 项目状态、目标、决策 | 暂时不引入图数据库 |
| Reference | 外部知识的位置 | 需求记录在指定文档中 |

这是 Auto Memory 的内容组织方式，并非四个独立数据库。

- **User**：记录用户能力、协作和表达偏好。
- **Feedback**：保存纠正、原因和未来应用条件，例如“不要仅根据搜索摘要生成科研结论；必须核查原文证据”。
- **Project**：保存代码和 Git 难以完整表达的决策原因、阶段目标和被否决的方案。
- **Reference**：保存知识的位置而非复制全部知识，例如 OpenViking 源码地址、项目需求文档路径。

Claude Code 的重要原则是，不重复保存可以从代码、Git 历史或已有 `CLAUDE.md` 低成本获得的信息。

### 2.3 OpenViking 的记忆分类

OpenViking 首先区分 Context Type：

| Context Type | 含义 | 来源 |
| --- | --- | --- |
| Resource | 外部知识与参考资料 | 论文、代码、文档 |
| Memory | 从交互积累的知识 | 用户信息、任务、经验 |
| Skill | 任务执行指南 | 工作流、脚本、工具说明 |

Memory 又可以进一步划分为：

| Memory Type | 职责 |
| --- | --- |
| Profile | 用户基本画像 |
| Preferences | 用户长期偏好 |
| Entities | 人员、项目、组织等实体知识 |
| Events | 事件、里程碑、技术决策 |
| Cases | 历史任务案例 |
| Trajectories | 可复用执行轨迹 |
| Experiences | 从执行结果归纳的经验 |

类型及派生流程依赖实际版本、Schema 与 Agent Evolution 配置。可以参见 [Context Types](https://docs.openviking.ai/en/concepts/02-context-types)。

<h4 id="23-openviking-的记忆分类-casestrajectories-与-experiences">Cases、Trajectories 与 Experiences</h4>

```text
Case：用户要求调研 Agent Memory，生成报告但存在引用错误。
Trajectory：搜索 → 筛选 → 提取摘要 → 生成报告 → 用户反馈。
Experience：仅依靠论文摘要无法保证引用可靠性，应增加原文核查。
```

Case 记录做过什么及结果；Trajectory 记录如何执行；Experience 记录从任务中学到了什么。

### 2.4 Hermes 与 Hindsight 的分类

Hermes 内置 `USER.md` 保存用户画像和偏好，`MEMORY.md` 保存环境事实、项目经验和方法。

| Hindsight 类型 | 含义 |
| --- | --- |
| World Facts | 外部世界的事实与陈述 |
| Experiences | Agent 自身的行为和经历 |
| Observations | 从相关事实归纳出的知识 |
| Mental Models | 围绕特定问题维护的综合认知 |

Mental Model 是独立维护的高层知识对象，并非普通 Recall API 中与 `world`、`experience`、`observation` 并列的第四个 Fact Type。原始论文中的 Opinion Network 与当前工程 API 分类也不应直接等同。

```text
World Fact：用户要求科研报告核查引用。
Experience：上一次 Agent 未核查引用，报告被要求修改。
Observation：科研报告应同时核查文献真实性和证据一致性。
Mental Model：用户的科研质量标准包括证据可追溯、引用准确及实验可复现。
```

World Fact 表示外部提供的事实性信息，不代表系统已经独立验证它真实。

### 2.5 认知记忆与工程分类对照

| 认知记忆 | Claude Code | OpenViking | Hermes + Hindsight |
| --- | --- | --- | --- |
| Working | Context Window、Compaction | Session Context | 当前 Session |
| Episodic | JSONL、项目历史 | Events、Cases | Experiences、Session |
| Semantic | User、Project、Reference | Profile、Preferences、Entities | World Facts、Observations |
| Procedural | Feedback、Skills | Trajectories、Experiences、Skills | Skills、归纳执行经验 |

这是理论映射，而不是官方的一一对应分类。例如 Feedback 同时具有语义记忆和程序性记忆的性质。

### 2.6 用户隔离（User Isolation）

<h4 id="26-用户隔离user-isolation-claude-code本地用户环境与项目目录">Claude Code：本地用户环境与项目目录</h4>

```text
User A
└── ~/.claude/projects/
    ├── Project A/memory/
    └── Project B/memory/
User B
└── ~/.claude/projects/
    └── Project C/memory/
```

不同操作系统用户通常有独立 Home Directory，不同项目具有独立 Auto Memory 目录。项目目录隔离不等同于完整多租户安全：共用操作系统账户或拥有广泛文件权限时，仍可能访问其他项目记忆。

<h4 id="26-用户隔离user-isolation-openviking多租户身份隔离">OpenViking：多租户身份隔离</h4>

```text
OpenViking Server
├── Account A
│   ├── Shared Resources
│   ├── User Alice
│   │   ├── Memories
│   │   ├── Sessions
│   │   └── Private Resources
│   └── User Bob
│       ├── Memories
│       └── Sessions
└── Account B
    └── 独立用户与资源空间
```

| 维度 | 作用 |
| --- | --- |
| Account | 组织、团队、租户边界 |
| User | 个人记忆及会话边界 |
| Peer | 用户内部特定交互对象空间 |
| URI | 目录范围 |
| ACL | 授权 |
| Context Type | 信息类型约束 |

示例 URI（具体路径和身份映射依版本配置而定）：

```text
viking://resources/
viking://user/alice/memories/
viking://user/alice/peers/researcher/memories/
```

底层存储可以加入 Account 前缀，即使两个 Account 中存在相同逻辑 URI，也映射到不同存储空间。正式部署应依据认证身份由服务端执行约束，不能仅依赖 Agent 自己填写正确路径。参见 [Multi-Tenant](https://docs.openviking.ai/en/concepts/11-multi-tenant)。

<h4 id="26-用户隔离user-isolation-hindsightmemory-bank-隔离">Hindsight：Memory Bank 隔离</h4>

```text
Hindsight Server
├── Bank: user-alice
│   ├── Facts
│   ├── Entities
│   ├── Observations
│   └── Mental Models
├── Bank: user-bob
│   ├── Facts
│   └── Observations
└── Bank: research-team
    └── Shared Knowledge
```

```python
client.recall(bank_id="user-alice", query="用户之前的技术选型")
```

同一个 Bank 内可通过 Tags 进行进一步的逻辑划分。

```yaml
bank_id: research-team
tags:
  - user:alice
  - project:auto-survey
  - agent:researcher
```

Bank ID 和 Tags 不是身份认证。上层应用或服务端仍需验证调用者是否有权访问相应 Bank 与 Tags 范围。

### 2.7 Agent 隔离（Agent Isolation）

即使多个 Agent 为同一用户工作，也可能需要独立记忆。例如 Researcher 维护来源质量经验，Writer 维护写作反馈，Reviewer 维护常见缺陷与验证方法，同时共同访问项目决策和用户核心约束。

<h4 id="27-agent-隔离agent-isolation-claude-codesubagent-memory">Claude Code：Subagent Memory</h4>

```yaml
---
name: researcher
description: Responsible for literature retrieval
memory: project
---
```

| Scope | 位置 | 共享范围 |
| --- | --- | --- |
| user | `~/.claude/agent-memory/<name>/` | 当前用户跨项目 |
| project | `.claude/agent-memory/<name>/` | 当前项目，可纳入 Git |
| local | `.claude/agent-memory-local/<name>/` | 本地项目 |

```text
.claude/agent-memory/
├── researcher/
│   ├── MEMORY.md
│   └── search_strategy.md
├── writer/
│   ├── MEMORY.md
│   └── writing_feedback.md
└── reviewer/
    ├── MEMORY.md
    └── common_errors.md
```

启用持久化记忆后，Subagent 可以加载专属入口并维护经验。普通 Subagent 的独立上下文与 Fork 继承父会话上下文是不同模式，参见 [Custom Subagents](https://code.claude.com/docs/en/sub-agents)。

独立目录首先实现上下文隔离，而不是严格安全隔离。若 Agent 拥有其他目录的 Read 权限，仍可能主动读取。需要结合 Tool Permissions、Hooks、Sandbox 与身份策略限制访问。

<h4 id="27-agent-隔离agent-isolation-openvikingnamespace-与身份映射">OpenViking：Namespace 与身份映射</h4>

可以根据实际授权模型将 Agent 映射为独立 User 或适用的 Peer 空间，例如：

```text
viking://user/researcher/memories/
viking://user/writer/memories/
viking://user/reviewer/memories/
viking://resources/shared-project/
```

这是应用层设计示例，不意味着系统会自动为所有 Subagent 分配 User。Peer 也不能直接替代完整的 Agent 授权模型。

<h4 id="27-agent-隔离agent-isolation-hindsightagent-specific-memory-bank">Hindsight：Agent-specific Memory Bank</h4>

```text
Bank: researcher-private
Bank: writer-private
Bank: reviewer-private
Bank: project-shared
```

独立 Bank 便于建立数据边界；共享 Bank 加 Tags 则有利于跨角色关联。Hindsight 的 Knowledge Banks 提供共享知识组织能力，参见 [Knowledge Banks](https://hindsight.vectorize.io/developer/knowledge-banks)。

### 2.8 隔离不仅发生在检索阶段

如果私人 Fact 被错误地整合为共享 Observation，即使后续原始 Fact 检索做了权限过滤，信息仍可能通过派生知识泄露。

| 隔离阶段 | 需要控制的问题 |
| --- | --- |
| Extraction | 从哪些会话提取记忆？ |
| Storage | 记忆归属于谁？ |
| Retrieval | 当前身份可以搜索哪些候选？ |
| Context Loading | 哪些信息可进入上下文？ |
| Write | 谁可以修改记忆？ |
| Consolidation | 哪些事实可以一起归纳？ |
| Sharing | 私有记忆何时允许进入共享空间？ |
| Deletion | 原始事实删除后如何处理派生知识？ |

Hindsight 支持按标签组合限定 Observation Scope。概念示例：

```yaml
observation_scopes:
  - ["user:alice"]
  - ["agent:researcher"]
  - ["project:auto-survey", "visibility:shared"]
```

配置必须遵循授权关系，不能无条件将私人记忆加入共享 Scope。派生知识的访问范围原则上不得超过其来源的授权范围，除非经过明确的共享或脱敏流程。

### 2.9 通用记忆隔离模型

```python
@dataclass
class MemoryRecord:
    memory_id: str
    tenant_id: str
    user_id: str
    agent_id: str
    project_id: str
    memory_type: str
    visibility: str
    content: str
    metadata: dict
    read_acl: list[str]
    write_acl: list[str]


def can_read(actor, memory):
    if actor.tenant_id != memory.tenant_id:
        return False
    return policy_engine.allows(actor=actor, action="read", resource=memory)
```

| 层次 | 实现方式 |
| --- | --- |
| 物理隔离 | 独立数据库、文件系统、部署实例 |
| 逻辑隔离 | Namespace、Bank |
| 检索隔离 | Metadata Filter、Scope Filter |
| 上下文隔离 | 不同 Agent 加载不同记忆 |
| 权限隔离 | ACL、Sandbox、Tool Permissions |
| 写入隔离 | 独立写入权限 |
| 归纳隔离 | 限制不同 Scope 的事实整合 |

> **本章结论**
> LLM 可以决定需要哪类知识（Semantic Routing），但程序必须决定允许访问哪些知识（Security Enforcement）。记忆类型、身份、组织与授权是四个不同的维度。

---

## 03. 记忆的检索机制（Memory Retrieval）

一个完整的记忆检索过程包含任务理解、范围选择、候选召回、排序融合、证据扩展以及上下文组装。

![记忆架构流程图 4](/images/agent-memory-architecture/diagram-4.svg)

| 问题 | 核心目标 |
| --- | --- |
| Where to retrieve | 从哪个记忆空间搜索 |
| What to retrieve | 召回哪些相关记忆 |
| How to load | 如何把记忆加入上下文 |

### 3.1 确定性加载（Deterministic Loading）

确定性加载不依赖 Embedding 或相关性排序，而是根据预先定义的规则直接加载信息。

<h4 id="31-确定性加载deterministic-loading-claude-code持久化指令与记忆入口">Claude Code：持久化指令与记忆入口</h4>

```text
~/.claude/CLAUDE.md       用户级指令
项目根目录 CLAUDE.md      项目级指令
MEMORY.md                 项目记忆入口
子目录 CLAUDE.md           按需加载的专项指令
.claude/rules/            可按路径触发的规则
```

示例：`.claude/rules/backend.md`。

```markdown
---
paths:
  - "backend/**/*.py"
---

# Backend Rules

所有 API 必须进行参数验证。
涉及数据库的操作必须考虑事务。
修改代码后运行 pytest。
```

当 Agent 访问匹配的后端文件时，相应规则可以触发加载。这不需要先计算规则与 Query 的向量相似度。适合项目规范及核心约束。

**确定性加载不意味着确定性遵守。** 必须强制执行的约束应该由 Hook、权限控制或程序校验执行，而不是仅依赖提示词。

<h4 id="31-确定性加载deterministic-loading-hermes常驻核心记忆与-frozen-snapshot">Hermes：常驻核心记忆与 Frozen Snapshot</h4>

Hermes 在会话启动时将 `USER.md` 和 `MEMORY.md` 纳入 System Prompt。与 Claude Code 不同，常驻的是具体的核心记忆，而不只是索引。

```text
Session 1 Start → 加载磁盘记忆 → 构建稳定 System Prompt
                                 ↓
                         会话执行及记忆写入
                                 ↓
                      磁盘记忆更新，前缀保持稳定
                                 ↓
Session 2 Start → 重新加载最新磁盘记忆
```

Frozen Snapshot 设计使 System Prompt 前缀相对稳定，从而提高 Prefix Cache 的复用机会。当前会话中的 `memory` 工具可以返回修改后的记忆状态，不必等待下一次会话才能知晓变化。

内置记忆达到容量限制时，Agent 需要主动缩短、合并或删除旧条目，而不是无条件追加。具体行为见 [Hermes Memory](https://hermes-agent.nousresearch.com/docs/user-guide/features/memory)。

| 信息 | 适合常驻加载？ |
| --- | --- |
| 用户核心偏好 | 是 |
| Agent 身份与职责 | 是 |
| 全局安全约束 | 是，但还需程序执行 |
| 项目核心规范 | 是 |
| 大量历史事件、论文、低频经验 | 否，适合按需检索 |

确定性加载的优势是信息始终可用，代价是无论是否相关都占用一定上下文。

### 3.2 LLM 主动检索（Agentic Retrieval）

Claude Code 的默认 Auto Memory 使用索引预加载、模型自主选择和文件工具读取，无需独立 Embedding 服务。

![记忆架构流程图 5](/images/agent-memory-architecture/diagram-5.svg)

例如索引包括：

```markdown
- [architecture.md](architecture.md)：项目架构与技术决策
- [testing.md](testing.md)：测试规范与历史错误
- [deployment.md](deployment.md)：部署环境及注意事项
- [user.md](user.md)：用户开发偏好
```

用户提出“继续之前的数据库连接池开发，并避免上一次测试的问题”。模型可以自主选择：

```python
# 概念性工具调用
Read("architecture.md")
Read("testing.md")
```

然后结合具体任务继续探索代码或历史会话。

数学抽象：

$$
R(q)=\operatorname{LLMSelect}(q,I_M,C)
$$

其中 $q$ 是查询，$I_M$ 是记忆索引，$C$ 是任务上下文。模型可以综合当前任务、记忆描述和已有信息进行决策。这不是 Claude Code 内部实际函数名。

| 优势 | 局限 |
| --- | --- |
| 不需要 Embedding 基础设施 | 文本索引占用上下文 |
| 能理解复杂任务意图 | 依赖模型自主选择能力 |
| 能够多轮探索 | 工具调用可能增加延迟 |
| 可结合代码和环境 | 难以呈现超大规模索引 |
| 文件可直接编辑和审计 | 可能遗漏未列入索引的记忆 |

### 3.3 向量检索（Semantic Retrieval）

向量检索是 OpenViking 和 Hindsight 的重要基础能力。Embedding 将查询与记忆映射至相容的语义向量空间：

$$
\mathbf{v}_q=E(q),\qquad \mathbf{v}_m=E(m)
$$

一种常用相关性度量是余弦相似度：

$$
\operatorname{sim}(q,m)=\frac{\mathbf{v}_q^\top\mathbf{v}_m}{\|\mathbf{v}_q\|\|\mathbf{v}_m\|}
$$

$$
R(q)=\operatorname{TopK}_{m\in M}\operatorname{sim}(q,m)
$$

<h4 id="33-向量检索semantic-retrieval-openviking-的多粒度向量化">OpenViking 的多粒度向量化</h4>

```text
memory/
├── .abstract.md
├── .overview.md
├── extraction.md
└── retrieval.md
```

| ID | 索引对象 | Level | 向量 |
| --- | --- | ---: | --- |
| 001 | memory 目录摘要 | 0 | Vector A |
| 002 | memory 目录概览 | 1 | Vector B |
| 003 | extraction.md | 2 | Vector C |
| 004 | retrieval.md | 2 | Vector D |

L0、L1、L2 可以形成独立向量记录，但不是每个普通文件都必须创建三个物理文件。

不同文件格式通过解析、内容提取、代码语义处理或兼容多模态模型转换为可向量化输入。

| 文件类型 | 可能的向量化输入 |
| --- | --- |
| Markdown / TXT | 正文或摘要 |
| PDF / Word / HTML | 解析后的文本及结构 |
| Python / C++ | 代码正文、代码骨架或摘要 |
| JSON / YAML | 文本内容 |
| 图片 | 图片本身或视觉描述 |
| 视频 / 音频 | 多模态输入或文本描述 |

实际支持格式与处理方式取决于 Parser、Embedding Model 和配置。

此前调研版本的 OpenViking 支持 `embedding.text_source` 配置：`content_only`（正文）、`summary_first`（优先摘要），并通过 `max_input_tokens` 控制输入预算。默认正文输入预算为 4096 Token，具体以所用版本配置为准。

**Embedding Input、Rerank Input 与 Stored Content 可以是三个不同的表示。**

例如一个长文件可能用经过长度控制的正文生成向量，用文件摘要进行 Rerank，而最终由 Agent 读取完整文件。使用摘要向量化的 L2 文件仍属于 L2，Level 代表索引所指的对象，而不是输入文本长度。

<h4 id="33-向量检索semantic-retrieval-各层级是否具有相同的召回概率">各层级是否具有相同的召回概率？</h4>

即便三个层级使用统一向量空间并共同参与检索，召回概率仍然不同：

- **Granularity Bias**：L0 主题集中，L2 细节丰富，分数分布不同。
- **Cardinality Imbalance**：例如 100 个 L0、100 个 L1 与 5,000 个 L2 共同竞争。
- **Hierarchical Redundancy**：同一目录的 L0、L1 与多个 L2 可能重复占用 Top-K。
- **Answer Sufficiency Gap**：高相关的摘要不一定包含具体答案。
- **Long-text Information Loss**：长文件可能因长度限制或语义稀释导致细节难以命中。

较新版本支持 Level Filter：

```python
# 只检索目录摘要
client.find(query="Agent Memory", level=0)

# 只检索详细文件
client.find(query="Agent Memory", level=2)

# 检索概览和详细文件
client.find(query="Agent Memory", level=[1, 2])
```

API 以安装版本为准，参见 [Retrieval](https://docs.openviking.ai/en/concepts/07-retrieval) 和 [Retrieval API](https://docs.openviking.ai/zh/api/06-retrieval)。

<h4 id="33-向量检索semantic-retrieval-改进方向查询自适应多粒度检索">改进方向：查询自适应多粒度检索</h4>

不同任务可分配不同层级的召回预算，再统一进行 Rerank、父子去重和证据充分性检查。例如宏观查询偏重 L0/L1，代码细节查询偏重 L2。

$$
S(q,m)=\alpha S_{\text{vector}}+\beta S_{\text{rerank}}+\gamma S_{\text{granularity}}-\lambda S_{\text{redundancy}}
$$

该公式为设计建议，而非 OpenViking 官方默认评分公式。

### 3.4 Metadata Filtering 与 Scope-aware Retrieval

向量只能表达语义关联，不能自然保证用户身份、知识类别与访问权限。

| ID | Owner | Context Type | 内容 | 相似度（示例） |
| --- | --- | --- | --- | ---: |
| 001 | Alice | Memory | Alice 偏好 Python | 0.91 |
| 002 | Bob | Memory | Bob 偏好 Python | 0.98 |
| 003 | Shared | Resource | Python 开发教程 | 0.96 |
| 004 | Alice | Skill | Python Agent 开发流程 | 0.94 |
| 005 | Alice | Memory | Alice 使用 Python 开发后端 | 0.85 |

Alice 查询个人技术偏好时，不能让 Bob 的高相似度记录进入合法候选集合。

```text
全部向量记录
      ↓
Account / Tenant Filter
      ↓
User / Permission Filter
      ↓
Context Type Filter
      ↓
URI / Bank / Tags Filter
      ↓
Level Filter
      ↓
Vector Similarity Search
```

这是逻辑过滤流程，实际查询不必依次执行独立扫描。

$$
M_{\text{allowed}}=\{m\in M\mid P(u,m)=1\}
$$

$$
M_{\text{scope}}=\{m\in M_{\text{allowed}}\mid F(q,m)=1\}
$$

$$
R(q,u)=\operatorname{TopK}_{m\in M_{\text{scope}}}\operatorname{sim}(E(q),E(m))
$$

$P$ 表示授权约束，$F$ 表示任务所需的类型及范围约束。

<h4 id="34-metadata-filtering-与-scope-aware-retrieval-openviking路径感知向量索引">OpenViking：路径感知向量索引</h4>

```python
client.find(query="Python 开发偏好", target_uri="viking://~/memories/")
client.find(query="Python 开发偏好", target_uri="viking://resources/")
```

两次查询可使用相同的 Query Embedding，却具有不同候选空间。底层向量索引维护 URI、上下文类型、Level 及相关元数据；路径索引可以结合 Bitmap 支持目录范围约束。

逻辑 SQL 伪代码：

```sql
SELECT uri, abstract, level, embedding
FROM context_index
WHERE account_id = :account
  AND context_type = 'memory'
  AND path_in_scope(uri, :target_uri)
  AND permission_check(:actor, uri)
ORDER BY vector_similarity(embedding, :query_vector) DESC
LIMIT 10;
```

这不是实际数据库 Schema。路径索引的技术背景见 [Inside the Context Database Architecture](https://blog.openviking.ai/post/openviking-context-database-architecture/)。

<h4 id="34-metadata-filtering-与-scope-aware-retrieval-intentanalyzer查询路由">IntentAnalyzer：查询路由</h4>

在支持并启用会话意图分析的检索模式下，OpenViking 可以将复杂请求拆分为 TypedQuery。

用户请求：“按照我之前的开发习惯，实现一个具有长期记忆功能的 Agent。”

| Query Type | 查询内容 |
| --- | --- |
| Memory | 用户之前的开发偏好 |
| Resource | Agent 长期记忆技术架构 |
| Skill | Agent 开发及测试流程 |

```python
# 职责抽象，不是完整官方定义
@dataclass
class TypedQuery:
    query: str
    context_type: str
    intent: str
    priority: int
```

不同 TypedQuery 可分别搜索相应范围并聚合结果。`find()` 更适合直接语义检索，`search()` 可利用会话上下文、意图分析及可用 Reranker。

<h4 id="34-metadata-filtering-与-scope-aware-retrieval-路由失败与权限边界">路由失败与权限边界</h4>

如果任务本来需要 Resource，却只搜索 Memory，再强的 Embedding 模型也无法召回被提前排除的信息。

应区分：权限过滤是不可绕过的硬约束；任务范围过滤是可以调整的检索策略。当证据不足时，可扩大合法语义搜索范围，但不能扩大未经授权的访问范围。

### 3.5 全文检索（Lexical Retrieval）

全文检索利用关键词、词项频率和文本匹配完成召回。典型机制有 Grep、BM25、SQLite FTS5。对类名、错误码、DOI、Git Commit ID、文件路径等精确标识尤其有效。

<h4 id="35-全文检索lexical-retrieval-bm25-基本原理">BM25 基本原理</h4>

$$
\operatorname{BM25}(q,d)=\sum_{t\in q}\operatorname{IDF}(t)\frac{f(t,d)(k_1+1)}{f(t,d)+k_1(1-b+b\frac{|d|}{\operatorname{avgdl}})}
$$

| 参数 | 含义 |
| --- | --- |
| $f(t,d)$ | 词项在文档中的出现次数 |
| IDF | 逆文档频率 |
| $\lvert d\rvert$ | 文档长度 |
| avgdl | 平均文档长度 |
| $k_1,b$ | 可调参数 |

<h4 id="35-全文检索lexical-retrieval-hermes原始-session-search">Hermes：原始 Session Search</h4>

Hermes 使用 SQLite 保存历史交互，通过 FTS5 检索实际历史消息，并可读取周围会话内容。

```python
session_search(query="PostgreSQL 连接池", limit=5)
```

| 任务 | 更适合的信息来源 |
| --- | --- |
| 用户现在使用什么技术栈 | 提炼记忆 |
| 用户何时决定采用 PostgreSQL | 原始历史 |
| 某次测试的具体报错 | 原始历史 |
| 用户通常如何要求测试 | 归纳记忆 |

<h4 id="35-全文检索lexical-retrieval-向量与全文检索的互补性">向量与全文检索的互补性</h4>

| 查询 | 向量检索 | 全文检索 |
| --- | --- | --- |
| 用户为什么选择轻量化架构 | 擅长语义匹配 | 可能缺少共同词项 |
| MemoryUpdaterV3 | 可能混淆相似标识符 | 擅长精确名称 |
| 上次失败的原因 | 可匹配相关描述 | 取决于关键词 |
| HTTP 429 | 可能召回其他错误码 | 容易定位准确记录 |

### 3.6 图检索（Graph Retrieval）

Hindsight 利用实体与记忆单元之间的关联构建记忆网络。不同于将所有事实视为独立向量，图检索能够沿关系发现间接相关信息。

例如：

```text
F1：用户正在开发 Auto-Survey。
F2：Auto-Survey 使用 PostgreSQL 存储知识。
F3：数据库中的知识记录包含论文来源。
F4：论文来源用于验证报告引用。
F5：Reviewer Agent 负责引用一致性检查。
```

![记忆架构流程图 6](/images/agent-memory-architecture/diagram-6.svg)

当用户询问“Auto-Survey 如何实现知识可信度管理？”时，图扩展有机会找到与初始查询没有直接词项匹配、但关系紧密的记忆。

| 连接类型 | 含义 |
| --- | --- |
| Entity Link | 共享实体 |
| Semantic Link | 语义相关 |
| Temporal Link | 时间关联 |
| Causal Link | 因果及事件关系 |

这里的图是自然语言事实及其实体关联构成的记忆网络，不应简单等同于传统 SPO 三元组数据库。底层可在 PostgreSQL 关系表中表达，不必须部署独立图数据库。

<h4 id="36-图检索graph-retrieval-entity-resolution实体消歧">Entity Resolution：实体消歧</h4>

例如 OpenViking、OV、open-viking 可能指向同一个实体。实体消歧尝试建立正确对应关系。

| 错误 | 影响 |
| --- | --- |
| False Split | 一个实体被拆成多个节点，导致知识割裂 |
| False Merge | 不同实体被错误合并，导致关联污染 |

False Merge 的风险尤其大，因为错误关系可能在后续图扩展和知识归纳中传播。

<h4 id="36-图检索graph-retrieval-spreading-activation扩散激活">Spreading Activation：扩散激活</h4>

从初始相关节点出发，将激活强度沿图连接传播。一种概念模型为：

$$
a_{t+1}(v)=\lambda\sum_{u\in N(v)}w_{uv}a_t(u)
$$

其中 $a_t(u)$ 是节点激活强度，$w_{uv}$ 是边权重，$\lambda$ 是衰减因子，$N(v)$ 是相邻节点集合。此公式为原理说明，并非 Hindsight 实际源码的精确评分公式。

向量检索擅长寻找相似信息，图检索擅长发现与已知信息相关联的其他信息。

### 3.7 时间感知检索（Temporal Retrieval）

```text
9 月：用户使用 SQLite。
10 月：SQLite 无法满足并发需求。
11 月：用户切换至 PostgreSQL。
```

“当前使用什么数据库”与“9 月使用什么数据库”需要不同的时间解释。

Hindsight 区分事件发生时间与信息获知时间：

| 字段 | 含义 |
| --- | --- |
| occurred_start | 事件发生的开始时间 |
| occurred_end | 事件发生的结束时间 |
| mentioned_at | Agent 获得该信息的时间 |

```yaml
text: 用户在2026年9月启动科研Agent项目
occurred_start: 2026-09-01
occurred_end: 2026-09-30
mentioned_at: 2026-11-30
```

示例日期范围用于表示月份粒度。区分这些字段可以避免将最近获知的历史事实误认为最近发生的事件。

```text
Query → Temporal Expression Parsing → 识别时间范围 → Temporal Retrieval
```

时间检索是 Hindsight 多路召回的一部分，时间分支的窗口不一定约束其他分支。严格的历史范围查询需要确认 API 是否提供跨分支硬过滤。

### 3.8 混合检索（Hybrid Retrieval）：Hindsight TEMPR

Hindsight 通过多路检索、排名融合及重排序形成完整的检索 Pipeline。

![记忆架构流程图 7](/images/agent-memory-architecture/diagram-7.svg)

| 检索分支 | 主要能力 |
| --- | --- |
| Semantic | 语义相似性 |
| Keyword | 精确词项匹配 |
| Graph | 实体与关系扩展 |
| Temporal | 时间范围与事件关联 |

<h4 id="38-混合检索hybrid-retrievalhindsight-tempr-reciprocal-rank-fusionrrf">Reciprocal Rank Fusion（RRF）</h4>

不同检索分支的分数尺度不一致，RRF 使用排名而非原始分数进行融合：

$$
S_{\text{RRF}}(m)=\sum_{i=1}^{n}\frac{1}{k+r_i(m)}
$$

$r_i(m)$ 为记忆在第 $i$ 个分支的排名，$k$ 为平滑常数，$n$ 为分支数量。未命中的分支不产生贡献。

| Memory | Semantic | Keyword | Graph | Temporal |
| --- | ---: | ---: | ---: | ---: |
| A | 1 | 3 | 2 | 5 |
| B | 2 | 1 | 4 | 8 |
| C | 8 | 7 | 1 | 1 |
| D | 3 | 未命中 | 未命中 | 未命中 |

D 虽有较高向量排名，却只有一个分支提供支持；A、B、C 得到多路支持。以上为示例，不是实测结果。

<h4 id="38-混合检索hybrid-retrievalhindsight-tempr-cross-encoder-reranking">Cross-Encoder Reranking</h4>

Bi-Encoder 分别编码查询和候选记忆：

$$
S(q,m)=\operatorname{sim}(E(q),E(m))
$$

Cross-Encoder 则联合编码二者：

$$
S_{\text{CE}}(q,m)=f_{\theta}(q,m)
$$

| 模型 | 输入方式 | 特点 |
| --- | --- | --- |
| Bi-Encoder | 独立编码 | 适合大规模召回 |
| Cross-Encoder | 联合编码 | 适合精细相关性排序 |

Cross-Encoder 一般仅作用于有限候选集合。此前调研的 Hindsight 默认路线还考虑记忆新旧程度、查询时间接近程度及 Observation 的支持证据等信号，概念形式为：

$$
S_{\text{final}}=S_{\text{CE}}\cdot B_{\text{recency}}\cdot B_{\text{temporal}}\cdot B_{\text{proof}}
$$

各项表示评分调整因子，并非跨版本固定公式。另有 Decision Model 路线可用于判断候选证据是否有助于回答问题。

<h4 id="38-混合检索hybrid-retrievalhindsight-tempr-不同-fact-type-的竞争与去冗余">不同 Fact Type 的竞争与去冗余</h4>

Recall 支持限制 `world`、`experience`、`observation` 等类型。较新实现可对多个类型分别进行检索，并通过 `prefer_observations` 等机制处理 Observation 与支持事实之间的重复。具体 API 参见 [Recall / Retrieval](https://hindsight.vectorize.io/developer/retrieval)。

### 3.9 Recall 与 Reflect：检索和记忆推理

```python
client.recall(
    bank_id="research-agent",
    query="用户的数据库技术选型",
    budget="mid",
    max_tokens=4096,
)
```

Recall 返回相关记忆，例如用户曾使用 SQLite、因并发需求切换 PostgreSQL、暂不采用 Redis。

```python
client.reflect(
    bank_id="research-agent",
    query="结合历史决策，推荐当前项目的数据库架构",
)
```

Reflect 可以在记忆系统内部执行多步检索、证据收集和综合，输出基于历史知识的建议。

![记忆架构流程图 8](/images/agent-memory-architecture/diagram-8.svg)

这是概念性的探索顺序，实际 Reflect Agent 可按需选择工具，并不必须每次逐级执行所有步骤。参见 [Reflect](https://hindsight.vectorize.io/developer/reflect)。

| 维度 | Recall | Reflect |
| --- | --- | --- |
| 返回内容 | 相关记忆集合 | 综合推理结果 |
| 多步探索 | 有限 | 支持 |
| 生成式推理 | 非主要职责 | 核心职责 |
| 成本 | 相对较低 | 相对较高 |
| 适用场景 | 获取具体信息 | 综合历史与决策背景 |

Recall 的 `budget` 用于控制检索探索程度，`max_tokens` 控制返回内容的 Token 预算。二者不是固定 Top-K。

Reflect 不应被理解为每次调用都会自动写回新的长期记忆。当前工程的持续知识更新主要由 Retain、Consolidation 与 Mental Model Refresh 完成。

### 3.10 Hermes × Hindsight：检索集成

Hermes 通过 Memory Provider 抽象对接外部记忆系统。内置记忆可与外部 Provider 并存，具体可用 Provider 以版本及插件配置为准。

```text
Hermes Agent Harness
        ↓
   Memory Manager
        ↓
   Memory Provider
        ├── Hindsight
        ├── OpenViking
        └── Other Providers
```

Hindsight 的核心操作 Retain、Recall、Reflect 可由 Agent 主动调用；Provider 还可以在每轮对话前进行自动记忆预取。

| 模式 | 自动检索注入 | Agent 主动调用 |
| --- | --- | --- |
| hybrid | 支持 | 支持 |
| context | 支持 | 不暴露相应主动工具 |
| tools | 不自动注入 | 支持 |

<h4 id="310-hermes--hindsight检索集成-异步预取与一轮延迟">异步预取与一轮延迟</h4>

此前调研的插件默认采用异步 Recall，结果可能在下一轮注入，而不是阻塞当前轮。首轮可在有限时间内等待自己的检索结果。

```text
Turn t   ：接收 Query → 后台启动 Recall → Agent 执行当前任务
Turn t+1 ：注入已完成的检索结果
```

优点是降低用户感知延迟；风险是上一轮检索结果可能与当前主题不一致。可以根据插件版本配置同步检索：

```json
{"recall_sync": true}
```

<h4 id="310-hermes--hindsight检索集成-observation-first-retrieval">Observation-first Retrieval</h4>

此前调研的 Hermes Hindsight 插件默认优先召回 `observation`，利用高信息密度的归纳知识减少重复原始事实占用。

```yaml
recall_types: observation
```

也可以按需扩大类型：

```yaml
recall_types: observation,world,experience
```

插件参数和默认值可能随版本变化，参见 [Hermes × Hindsight Integration](https://hindsight.vectorize.io/sdks/integrations/hermes)。

### 3.11 检索后的上下文组装（Context Assembly）

检索结果不应该无条件全部注入模型。理想的组装流程：

```text
Retrieved Memories
  → Permission Validation
  → Relevance Filtering
  → Deduplication
  → Temporal Validation
  → Evidence Sufficiency
  → Token Budget Allocation
  → Final Context
```

| 维度 | 含义 |
| --- | --- |
| Relevance | 是否与任务相关 |
| Sufficiency | 是否足以支持回答 |
| Redundancy | 是否与已有上下文重复 |
| Trustworthiness | 信息来源是否可信 |
| Temporal Validity | 信息是否仍然有效 |
| Token Cost | 加载成本 |
| Permissions | 当前 Agent 是否有权使用 |

<h4 id="311-检索后的上下文组装context-assembly-token-budget-与-top-k">Token Budget 与 Top-K</h4>

十条短记忆可能只有 500 Token，十条长记忆可能超过 30,000 Token。固定 Top-K 不能保证上下文成本。

| Memory | 价值评分（示例） | Token |
| --- | ---: | ---: |
| M1 | 0.95 | 1,000 |
| M2 | 0.90 | 500 |
| M3 | 0.85 | 3,000 |
| M4 | 0.80 | 300 |
| M5 | 0.75 | 200 |

在 2,000 Token 预算下，不一定可以简单按分数顺序选择。可以将问题抽象成带冗余惩罚的背包优化：

$$
\max_{S\subseteq M}\left[\sum_{m\in S}V(m)-\lambda\operatorname{Redundancy}(S)\right]
$$

$$
\text{s.t.}\quad\sum_{m\in S}\operatorname{Tokens}(m)\leq B
$$

工程中常使用按排序填充、摘要压缩、父子节点去重、动态预算配额等近似策略。

不同层级的价值也不相同：L0 提供导航，L2 提供详细证据，Observation 提供归纳知识，Source Fact 提供可追溯支持信息。普通任务可以优先高密度知识，科研及关键决策则需要按需回溯证据。

### 3.12 三种系统检索对比

| 机制 | Claude Code | OpenViking | Hermes + Hindsight |
| --- | --- | --- | --- |
| Deterministic Loading | 核心能力 | 可由 Harness 实现 | 核心能力 |
| Agentic Retrieval | 核心能力 | 按需下钻 | Reflect |
| Semantic Retrieval | 默认记忆不依赖 | 核心能力 | 核心能力 |
| Metadata Filtering | 路径与工具约束 | 类型、路径、身份、层级 | Bank、Tags、Fact Type |
| Lexical Retrieval | 文件搜索 | 文件搜索 | BM25、FTS5 |
| Graph Retrieval | 非核心机制 | 非核心机制 | 支持 |
| Temporal Retrieval | 历史回溯 | 元数据及实现 | 专门检索分支 |
| Rerank | 模型自主选择 | 可选重排序 | Cross-Encoder 等 |
| Rank Fusion | 非核心机制 | 依实现而定 | RRF |
| Memory Reasoning | 主 Agent | 上层 Agent 为主 | Reflect |
| Token Budget | 索引限制与 Compaction | 上下文检索模式 | Recall Budget |

> **本章结论**
> 记忆检索不是简单的 Top-K 相似度搜索，而是任务理解、授权过滤、多策略召回、证据扩展与上下文组装的完整过程。语义相关性与答案充分性必须区分。

---

## 04. 记忆的写入与演化（Memory Lifecycle）

只支持存储和检索的系统更接近被动知识库。长期学习还需要记忆提取、更新、整合、失效以及经验复用。

![记忆架构流程图 9](/images/agent-memory-architecture/diagram-9.svg)

### 4.1 记忆提取（Memory Extraction）

<h4 id="41-记忆提取memory-extraction-claude-codeagent-自主提取">Claude Code：Agent 自主提取</h4>

```text
User Interaction
  → LLM 判断长期价值
  → 检查已有记忆
  → Write / Edit
  → 更新 MEMORY.md
```

用户要求“以后数据库集成测试必须连接真实数据库”时，Agent 可以写入 `feedback_testing.md` 并更新索引。优点是轻量、灵活、可与执行过程结合；不足是提取时机与覆盖率主要依赖模型判断。公开文档不保证每次 Session 结束都执行全量提取。

<h4 id="41-记忆提取memory-extraction-openvikingschema-driven-extraction">OpenViking：Schema-driven Extraction</h4>

```text
Create Session → Add Messages → Commit
    → 同步归档原始消息
    → 异步摘要与记忆提取
    → 更新长期记忆及索引
```

Session Commit 将原始归档和异步处理分离，可以减少对交互的阻塞。Memory Type Schema 为提取内容、字段和位置提供约束。

科研实验记忆的概念示例（非直接可用官方配置）：

```yaml
name: experiment
fields:
  experiment_name: string
  hypothesis: string
  dataset: string
  baseline: string
  metrics: object
  conclusion: string
  limitations: string
  evidence: list
```

原始对话保存在 Session 的 `messages.jsonl` 及归档中，不等同于长期记忆索引。此前调研版本的原始会话历史采用线性搜索，而非默认统一向量索引。详见 [Session Management](https://docs.openviking.ai/en/concepts/08-session)。

<h4 id="41-记忆提取memory-extraction-hindsightretain-与-narrative-fact-extraction">Hindsight：Retain 与 Narrative Fact Extraction</h4>

```text
Raw Text → Document / Chunk
    → LLM Fact Extraction
    → Entity Recognition & Temporal Extraction
    → Entity Resolution
    → Embedding Generation
    → Graph Construction
    → Persistent Storage
```

Retain 提取自包含的叙事事实，并建立实体、时间、向量及来源关系。并非所有模式都执行完整的 LLM 提取；此前调研版本支持 concise、verbose、custom、verbatim、chunks 等模式，其中 chunks 模式可以跳过 LLM 事实与实体提取。参见 [Retain](https://hindsight.vectorize.io/developer/retain)。

| 维度 | Claude Code | OpenViking | Hindsight |
| --- | --- | --- | --- |
| 决策主体 | Agent 自身 | 记忆提取流程 | Retain Pipeline |
| 提取约束 | Prompt 与文件规范 | Memory Schema | Extraction Strategy |
| 结果 | Markdown 记忆 | 分类记忆文件 | Narrative Facts |
| 时机 | 任务执行过程中 | Session Commit 等 | Retain 调用 |
| 结构化程度 | 灵活 | 较高 | 较高 |
| 额外计算开销 | 相对较低 | 依配置 | 可能较高 |

此成本对比是架构层面的定性分析，不是统一硬件与模型下的性能测试。

### 4.2 记忆价值判断（Memory Value Assessment）

| 信息 | 长期价值 |
| --- | --- |
| 一次临时终端输出 | 较低 |
| 可以随时读取的代码 | 较低 |
| 用户长期偏好 | 较高 |
| 用户反复纠正的错误 | 较高 |
| 技术决策背后的原因 | 较高 |
| 已验证的执行策略 | 较高 |
| 未证实的模型猜测 | 不应直接当作可信知识 |

区分 Memory、Environment 与 Resource：长期记忆应优先保存难以低成本重新获得且对未来任务有价值的信息，而不是充当代码、文档和环境的重复副本。

概念性价值函数：

$$
V(m)=\alpha U(m)+\beta P(m)+\gamma C(m)-\lambda R(m)-\mu D(m)
$$

| 变量 | 含义 |
| --- | --- |
| $U(m)$ | 未来任务使用价值 |
| $P(m)$ | 持久性 |
| $C(m)$ | 重新获取信息的成本 |
| $R(m)$ | 冗余程度 |
| $D(m)$ | 失效或污染风险 |

这是通用设计建议，不是三个系统统一采用的算法。

### 4.3 记忆更新与冲突处理

| 操作 | 含义 |
| --- | --- |
| ADD | 新增记忆 |
| UPDATE | 修改已有记忆 |
| MERGE | 合并相关记忆 |
| DELETE | 删除 |
| INVALIDATE | 标记失效 |
| NO-OP | 无须修改 |

实际接口与支持范围各不相同。

假设初始记忆为“项目使用 SQLite”，后来用户决定切换 PostgreSQL。简单追加会导致新旧记忆同时被召回；合理的表示则区分当前状态和历史事件。

```yaml
memory_id: database_selection
current_value: PostgreSQL
status: active
valid_from: 2026-11-01
previous_values:
  - value: SQLite
    valid_until: 2026-10-31
reason: 并发访问需求增加
```

当前状态（Current State）回答“现在是什么”，历史事件（Historical Event）回答“曾经是什么、如何变化”。不应简单覆盖全部历史，也不能把历史事实误认为当前状态。

### 4.4 记忆整合（Memory Consolidation）

<h4 id="44-记忆整合memory-consolidation-claude-code自主文件整合">Claude Code：自主文件整合</h4>

```text
重复记忆 → LLM 识别 → 合并主题文件 → 清理旧索引 → 更新 MEMORY.md
```

当索引接近容量限制时，可以提醒模型整理记忆。方法灵活，但默认没有强制统一的证据依赖图。

<h4 id="44-记忆整合memory-consolidation-openviking结构化更新">OpenViking：结构化更新</h4>

```text
Session Messages + Existing Memories
     → Schema-driven Extraction
     → Memory Update
     → Semantic Index Refresh
```

会话归档可以包含记忆变更日志，用于观察实际更新。目标是根据新信息更新对应知识，而非无条件新增向量。

<h4 id="44-记忆整合memory-consolidation-hindsightobservation-consolidation">Hindsight：Observation Consolidation</h4>

```text
F1：用户要求检查论文 DOI。
F2：用户要求核查论文作者和标题。
F3：用户要求引用与原文结论一致。
F4：用户不接受未经核验的搜索摘要。
```

整合后：

```text
O1：用户对学术报告具有较高的证据可信度要求。
    引用时需要验证文献真实性、出版信息与论断的原文依据。

Supporting Facts: F1, F2, F3, F4
```

系统根据新事实与已有 Observation 进行归纳、更新、证据补充及去冗余。这不仅是相似文本去重，更是知识状态维护。

| 维度 | Summarization | Consolidation |
| --- | --- | --- |
| 主要目标 | 压缩信息 | 形成稳定知识 |
| 输入 | 一段或多段文本 | 多条相关记忆 |
| 输出 | 摘要 | 归纳事实、经验或判断 |
| 维护知识状态 | 不一定 | 通常需要 |
| 处理新旧冲突 | 不一定 | 应考虑 |
| 保留证据关联 | 可选 | 对可信记忆重要 |

压缩十次对话得到摘要属于 Summarization；从十次任务失败中提炼有效的预防策略更接近 Consolidation。

### 4.5 记忆溯源（Memory Provenance）

```text
原始文献 → Fact → Observation → Mental Model → Agent Decision
```

若决策出现错误，需要定位问题源头、归纳环节、依赖该事实的高层知识以及使用过该记忆的任务。

建议数据结构：

```yaml
memory_id: observation_001
type: observation
status: active
created_at: 2026-11-25
updated_at: 2026-11-30
source_fact_ids:
  - fact_001
  - fact_004
  - fact_007
source_documents:
  - document_023
source_sessions:
  - session_128
derived_from:
  - memory_009
used_by:
  - task_101
  - task_105
```

| 系统 | 溯源方式 |
| --- | --- |
| Claude Code | 文件内容、引用路径、原始会话 |
| OpenViking | URI、Session Archive、记忆变更日志 |
| Hindsight | Observation、Source Fact、Document、Chunk 关联 |

$$
\text{Provenance}\neq\text{Truthfulness}
$$

知道来源不等于内容真实。多个支持事实也可能来自同一错误来源，证据数量不等同于证据独立性与可靠性。

### 4.6 记忆失效、遗忘与回滚

<h4 id="46-记忆失效遗忘与回滚-memory-invalidation">Memory Invalidation</h4>

假设 Observation O1 认为方法 A 优于方法 B，依赖 F1 实验结果、F2 指标统计及 F3 对比实验。后来发现 F1 有数据泄漏，则不能只删除 F1 而保留 O1。

![记忆架构流程图 10](/images/agent-memory-architecture/diagram-10.svg)

Hindsight 支持删除来源文档或事实后，处理受影响的 Observation，并使剩余相关事实重新参与整合。参见 [Observations](https://hindsight.vectorize.io/developer/observations)。实际传播范围依版本及知识对象而定，不应直接假定所有派生对象都自动同步更新。

<h4 id="46-记忆失效遗忘与回滚-memory-forgetting">Memory Forgetting</h4>

| 策略 | 含义 |
| --- | --- |
| TTL | 超过保留期限后清理 |
| Recency Decay | 随时间降低召回优先级 |
| Frequency-based | 按使用频率调整重要性 |
| Redundancy Removal | 删除重复记忆 |
| Semantic Invalidation | 标记已经不成立的知识 |
| Manual Deletion | 根据用户或管理员要求删除 |

低频不等于低价值，例如罕见但严重的安全事故经验。遗忘需要综合持久性、风险、使用价值与用户保留要求。

Claude Code 的普通本地 CLI 会话有可配置清理周期（此前调研默认 30 天），Auto Memory 与会话过期清理相互独立。原始会话删除可能导致长期记忆失去证据来源，应根据业务需求设计保留策略。

<h4 id="46-记忆失效遗忘与回滚-memory-versioning-与-rollback">Memory Versioning 与 Rollback</h4>

```text
memory_001
├── version_1
├── version_2
├── version_3
└── current → version_3
```

```yaml
version: 3
previous_version: 2
change_reason: 用户确认数据库选型发生变化
updated_by: memory_manager
evidence:
  - session_023
```

回滚应同步处理向量索引、派生知识和依赖关系，而不只是恢复文件正文。这是建议机制，不表示三个产品均内置完整版本回滚。

### 4.7 Agent Evolution：从记忆到执行能力

![记忆架构流程图 11](/images/agent-memory-architecture/diagram-11.svg)

| 系统 | 经验演化机制 |
| --- | --- |
| Claude Code | 用户反馈 → Feedback Memory → 后续任务读取与行为调整 |
| OpenViking | Case → Trajectory → Experience → 后续任务召回，依配置启用 |
| Hermes | 有效任务方法 → 可复用 Skill |
| Hindsight | New Facts → Updated Observations → Refreshed Mental Models → Recall / Reflect |

外部记忆驱动的自我进化不等同于模型参数更新，也不保证能力自动提升。需要验证经验有效性、确保适用条件，并正确召回和执行。

### 4.8 生命周期对比

| 维度 | Claude Code | OpenViking | Hindsight |
| --- | --- | --- | --- |
| Extraction | Agent 自主判断 | Schema-driven | Narrative Fact Extraction |
| Storage | Markdown | VikingFS | PostgreSQL 等 |
| Update | 文件编辑 | 记忆更新模块 | Facts / Observations |
| Consolidation | 自主管理 | 分类记忆整合 | Observation Consolidation |
| Provenance | 文件与历史 | URI 与 Session | Fact / Document / Chunk |
| Invalidation | 修改或删除 | 记忆状态及文件管理 | 派生 Observation 失效 |
| Experience | Feedback / Skills | Cases / Trajectories / Experiences | Experiences / Observations |
| Evolution | 自主经验复用 | 任务经验沉淀 | 持续认知更新 |

> **本章结论**
> 长期记忆应当被视为持续演化的知识状态，而非仅允许追加记录的静态数据库。写入价值、冲突处理、证据溯源与失效传播决定记忆系统能否长期可靠运行。

---

## 05. 综合架构设计（Unified Agent Memory Architecture）

本章是基于三个系统提出的工程设计方案，而不是任何一个系统的现有完整实现。

### 5.1 三种架构的核心设计哲学

| 系统 | 设计哲学 | 主要解决的问题 |
| --- | --- | --- |
| Claude Code | Agent-centric Memory | 如何让 Agent 自主管理和使用记忆 |
| OpenViking | Database-centric Context | 如何组织和访问大规模异构上下文 |
| Hindsight | Knowledge-centric Memory | 如何从事实持续形成可复用知识 |

### 5.2 推荐的混合式架构

![记忆架构流程图 12](/images/agent-memory-architecture/diagram-12.svg)

| 模块 | 内容 | 借鉴对象 |
| --- | --- | --- |
| Core Memory | 用户偏好、核心状态、行为约束、记忆入口 | Hermes / Claude Code |
| Resource Store | 论文、文档、代码、数据集、外部参考 | OpenViking |
| Semantic Memory | Facts、Entity Graph、Observations、Mental Models | Hindsight |
| Episodic Memory | Session、消息、工具执行、任务结果 | 三者 |
| Procedural Memory | Skills、Workflows、Verified Experiences | 三者 |

Core Memory 应保持小规模；Resource Store 使用 URI、目录结构、分层摘要和索引；Semantic Memory 支持跨会话检索与知识归纳；Episodic Memory 保留原始记录，按需建立全文或语义索引；Procedural Memory 将经过验证的经验固化为工作流、脚本或规则。

### 5.3 统一记忆数据模型

```python
from dataclasses import dataclass
from datetime import datetime


@dataclass
class MemoryRecord:
    # Identity
    memory_id: str
    tenant_id: str
    user_id: str
    agent_id: str | None
    project_id: str | None

    # Classification
    memory_type: str
    abstraction_level: int
    visibility: str

    # Content
    content: str
    abstract: str
    uri: str | None

    # Retrieval
    embedding: list[float] | None
    tags: list[str]
    entities: list[str]

    # Temporal Information
    created_at: datetime
    updated_at: datetime
    occurred_at: datetime | None
    valid_from: datetime | None
    valid_until: datetime | None

    # Trust & Lifecycle
    status: str
    confidence: float | None
    version: int

    # Provenance
    source_ids: list[str]
    derived_from: list[str]

    # Permission
    read_acl: list[str]
    write_acl: list[str]
```

| 字段集合 | 对应问题 |
| --- | --- |
| Identity / Visibility / ACL | 用户及 Agent 隔离 |
| Memory Type | 分类 |
| Abstraction Level | 分层 |
| Embedding / Entities / Tags | 检索 |
| Temporal / Version / Status | 生命周期 |
| Source IDs / Derived From | 溯源 |

实际系统可以将字段拆分至不同存储表。特别是访问层级、信息粒度和知识抽象若同时存在，建议使用独立字段表达，而非强制合并成一个 Level。

### 5.4 Memory Router：统一检索路由

| 查询 | 推荐路由 |
| --- | --- |
| 用户偏好什么开发语言？ | Core Memory / Observation |
| 某篇论文提出什么算法？ | Resource Store |
| 上次实验为何失败？ | Episodic Memory / Experience |
| 这类任务应该如何执行？ | Procedural Memory |
| 综合历史推荐技术方案 | Reflect |
| 某条结论是否可信？ | Source Facts / Original Evidence |

```text
User Query → Task Intent Analysis → 检查 Core Memory
    ├── 信息充分 → 执行任务
    └── 不充分 → Memory Router
                   ├── Resource Search
                   ├── Fact Search
                   ├── Session Search
                   ├── Skill Search
                   └── Reflect
                          ↓
                  Evidence Sufficiency Check
                          ↓
                    Context Assembly
```

Router 可使用 LLM 做语义决策，但授权过滤由程序确定，不允许模型自行解除权限约束。

### 5.5 Memory Write Gate：可信记忆门控

对于科研 Agent，可以在记忆写入和归纳前引入明确的可信度门控。

```text
Memory Candidate
      ↓
Value Assessment
      ↓
Source Verification
      ↓
Evidence Alignment
      ↓
Scope / Permission Check
      ↓
Conflict Detection
      ↓
Trust Assessment
      ├── active
      ├── need_revised
      ├── disabled
      └── rejected
```

| Status | 含义 |
| --- | --- |
| active | 当前有效并允许使用 |
| need_revised | 存在冲突或需要重新验证 |
| disabled | 暂时禁止用于正常推理 |
| rejected | 候选未通过写入门控 |

```text
文献真实存在
  ≠ 文献内容真实可靠
  ≠ 文献支持当前论断
  ≠ 当前论断适用于其他场景
```

对于高可信知识管理，证据验证应发生在写入和归纳前，而不仅是检索后。否则错误事实可能在多次抽象之后形成难以识别的错误高层知识。

### 5.6 记忆架构评估指标

| 评估维度 | 推荐指标 |
| --- | --- |
| 记忆提取 | Extraction Precision / Recall |
| 语义检索 | Recall@K、MRR、NDCG |
| 多跳检索 | Multi-hop Evidence Recall |
| 时间理解 | Temporal Accuracy |
| 知识归纳 | Consolidation Accuracy |
| 冗余控制 | Memory Redundancy Rate |
| 记忆冲突 | Conflict Resolution Accuracy |
| 用户隔离 | Cross-user Leakage Rate |
| Agent 隔离 | Unauthorized Access Rate |
| 证据溯源 | Provenance Accuracy |
| 失效传播 | Invalidation Propagation Accuracy |
| 成本 | Token Cost、LLM Calls |
| 效率 | P50 / P95 Retrieval Latency |
| 新鲜度 | Write-to-search Latency |
| 最终任务效果 | Task Success Rate |

<h4 id="56-记忆架构评估指标-answer-sufficiency">Answer Sufficiency</h4>

$$
\operatorname{SufficiencyRate}=\frac{N_{\text{sufficient}}}{N_{\text{queries}}}
$$

衡量检索结果是否足以支撑任务，区别于只衡量相关候选命中的 Recall@K。

<h4 id="56-记忆架构评估指标-memory-redundancy-rate">Memory Redundancy Rate</h4>

$$
\operatorname{RedundancyRate}=\frac{N_{\text{redundant}}}{N_{\text{retrieved}}}
$$

需要预先定义冗余判定标准，例如父子摘要重复、语义近重复或事实内容重复。

<h4 id="56-记忆架构评估指标-unauthorized-retrieval-rate">Unauthorized Retrieval Rate</h4>

$$
\operatorname{LeakageRate}=\frac{N_{\text{unauthorized results}}}{N_{\text{retrieved results}}}
$$

还应独立测量恶意请求成功率、身份伪造、直接文件访问及跨 Scope 归纳泄露。授权隔离的目标为零泄露。

<h4 id="56-记忆架构评估指标-memory-utility">Memory Utility</h4>

$$
\Delta U=P_{\text{with memory}}-P_{\text{without memory}}
$$

在相同任务、模型与预算等受控条件下，比较使用记忆与不使用记忆的最终任务表现。检索指标好并不保证任务表现提升。

---

## 06. 三种架构的最终对比

| 维度 | Claude Code | OpenViking | Hermes + Hindsight |
| --- | --- | --- | --- |
| 设计哲学 | Agent 自主管理 | 统一上下文组织 | 持续知识学习 |
| 分层依据 | 访问成本 | 信息粒度 | 知识抽象 |
| 核心索引 | MEMORY.md | Vector Index | Vector、Text、Graph |
| 检索单元 | 主题文件 | 目录摘要与文件 | Narrative Fact / Observation |
| 核心记忆常驻 | 支持 | 上层实现 | 支持 |
| 原始对话 | JSONL | JSONL | SQLite / Documents |
| 主要分类 | User、Feedback、Project、Reference | Profile、Preferences、Events 等 | World、Experience、Observation |
| 用户隔离 | 本地环境与项目 | Account、User、ACL | Bank、授权 |
| Agent 隔离 | Subagent Scope | User、Peer、URI | Bank、Tags、授权 |
| 向量检索 | 默认不依赖 | 支持 | 支持 |
| 主动检索 | LLM 文件探索 | 按需读取 | Reflect |
| 图检索 | 非核心机制 | 非核心机制 | 支持 |
| 时间检索 | 历史回溯 | 元数据及实现 | 专门设计 |
| 记忆提取 | 自主管理 | Schema-driven | Fact Extraction |
| 知识归纳 | 自主文件整合 | 分类记忆更新 | Observations |
| 高层知识 | 记忆与 Skills | Experiences | Mental Models |
| 溯源 | 文件与会话 | URI / Archive | Fact / Chunk / Document |
| 基础设施复杂度 | 较低 | 中等 | 较高 |
| 适用场景 | Coding Agent、项目助手 | 大规模异构上下文 | 长期交互、认知型 Agent |

### 6.1 不同场景的技术选择

| 场景 | 推荐借鉴 |
| --- | --- |
| 本地 Coding Agent | Claude Code |
| 项目级开发助手 | Claude Code + Core Memory |
| 大规模论文知识库 | OpenViking |
| 企业多租户知识助手 | OpenViking + 严格授权 |
| 长期个人 AI 助手 | Hermes + Hindsight |
| 跨会话用户建模 | Hindsight |
| 多 Agent 科研系统 | 三者结合 |
| 高可信知识管理 | Hindsight + 自研可信度门控 |

没有一种架构在所有场景下都更好。小规模高价值记忆使用 Markdown 和 LLM 主动读取可能足够；大规模上下文需要外部索引；跨历史任务知识归纳和关系推理则更适合 Hindsight 式结构化记忆。架构选择应结合规模、准确性、延迟、成本与安全要求。

---

## 07. 核心知识点总结

| 设计原则 | 核心认识 |
| --- | --- |
| Progressive Disclosure | 低成本索引与高成本详细信息分离 |
| Memory Hierarchy | 访问层级、信息粒度、知识抽象不能混淆 |
| Memory Taxonomy | 根据知识性质和用途分类 |
| Scope Isolation | 记忆所有权与语义分类解耦 |
| Permission Enforcement | LLM 决定搜索需求，程序决定访问权限 |
| Hybrid Retrieval | 向量、关键词、图和时间检索互补 |
| Evidence Sufficiency | 相关性高不代表足以回答问题 |
| Context Assembly | 筛选、去重、验证、预算控制 |
| Memory Consolidation | 从零散事实形成稳定可复用的知识 |
| Memory Provenance | 保留原始来源和派生关系 |
| Memory Invalidation | 底层证据失效时处理依赖知识 |
| Memory Evolution | 通过已验证经验改善未来任务 |

一个优秀的 Agent Memory System 应具备五种能力：

1. Know what to remember：知道什么值得记住。
2. Know where to remember：知道记忆应该存放在哪里。
3. Know when to retrieve：知道何时需要检索记忆。
4. Know what to trust：知道哪些记忆可以被信任。
5. Know when to forget：知道何时需要更新、失效或遗忘。

> **最终结论**
> Agent Memory 的核心价值不是扩大 Agent 能够存储的信息数量，而是提高历史信息转化为当前决策和未来执行能力的效率。

---

## 08. 参考资料（References）

### Claude Code

| 资料 | 内容 |
| --- | --- |
| [How Claude remembers your project](https://code.claude.com/docs/en/memory) | Auto Memory 与持久化指令 |
| [Explore the .claude directory](https://code.claude.com/docs/en/claude-directory) | 文件组织与本地存储 |
| [How Claude Code works](https://code.claude.com/docs/en/how-claude-code-works) | Agent Harness |
| [Explore the context window](https://code.claude.com/docs/en/context-window) | 上下文管理与 Compaction |
| [Create custom subagents](https://code.claude.com/docs/en/sub-agents) | Subagent 记忆与隔离 |
| [Skills](https://code.claude.com/docs/en/skills) | 程序性知识及渐进式加载 |

### OpenViking

| 资料 | 内容 |
| --- | --- |
| [OpenViking GitHub](https://github.com/volcengine/OpenViking) | 项目源码 |
| [Context Types](https://docs.openviking.ai/en/concepts/02-context-types) | 上下文与记忆分类 |
| [Context Layers](https://docs.openviking.ai/en/concepts/03-context-layers) | L0、L1、L2 分层 |
| [Retrieval Mechanism](https://docs.openviking.ai/en/concepts/07-retrieval) | 全局向量检索与重排序 |
| [Session Management](https://docs.openviking.ai/en/concepts/08-session) | 会话与记忆提取 |
| [Multi-Tenant](https://docs.openviking.ai/en/concepts/11-multi-tenant) | 用户与租户隔离 |
| [Configuration](https://docs.openviking.ai/en/guides/01-configuration) | Embedding 与服务配置 |
| [Inside the Context Database Architecture](https://blog.openviking.ai/post/openviking-context-database-architecture/) | 路径索引与向量引擎 |

### Hermes Agent

| 资料 | 内容 |
| --- | --- |
| [Hermes Agent GitHub](https://github.com/NousResearch/hermes-agent) | Agent Harness 源码 |
| [Persistent Memory](https://hermes-agent.nousresearch.com/docs/user-guide/features/memory) | 内置记忆与历史检索 |
| [Memory Providers](https://hermes-agent.nousresearch.com/docs/user-guide/features/memory-providers) | 外部记忆接口 |
| [Hermes × Hindsight](https://hindsight.vectorize.io/sdks/integrations/hermes) | Hindsight 集成机制 |

### Hindsight

| 资料 | 内容 |
| --- | --- |
| [Hindsight GitHub](https://github.com/vectorize-io/hindsight) | 记忆系统源码 |
| [Hindsight: Structured Agent Memory that Retains, Recalls, and Reflects](https://aclanthology.org/2026.acl-demo.27/) | ACL 2026 系统演示论文 |
| [Retain](https://hindsight.vectorize.io/developer/retain) | 事实提取与记忆写入 |
| [Recall / Retrieval](https://hindsight.vectorize.io/developer/retrieval) | 多路检索与融合 |
| [Reflect](https://hindsight.vectorize.io/developer/reflect) | Agentic Memory Reasoning |
| [Observations](https://hindsight.vectorize.io/developer/observations) | 知识归纳及失效 |
| [Mental Models](https://hindsight.vectorize.io/developer/mental-models) | 高层认知模型 |
| [Knowledge Banks](https://hindsight.vectorize.io/developer/knowledge-banks) | 共享知识空间 |

---

*笔记说明：本文根据 2026-11-30 的对话调研笔记整理为 Obsidian Markdown，保留原有四条技术主线及综合架构分析，并将部分流程转换为 Mermaid 图。版本相关参数和参考链接沿用此前调研结果，本次文件整理未重新逐项核验。示例数据、伪代码、数学抽象、评估指标和可信记忆门控属于工程设计建议，不代表三个系统的官方实现；尚未开展同一环境下的源码级验证或性能对比实验。*
