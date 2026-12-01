# KPBot 方法论（本循环的纪律来源）

本任务的 plan/分析纪律来自 KPBot app-tuner 的 profiling-advisor 与
server-application-optimization skill，浓缩为以下条款。**原件是权威**：
`<kpbot_skills_dir>/Plugins/app-tuner/skills/kpbot-profiling-advisor/SKILL.md`
（由知识路由注入），冲突时以原件为准。

## 假设纪律（A 阶段）

1. 先问：一单位工作（decode 一个 token / prefill 一个 batch）需要多少计算、
   移动多少数据，哪个环节在等？
2. 每个假设挂一个**机制类**（memory / compute / parallel / io / scheduling /
   build）和一条**证据**（基线数字或上轮 oracle 日志）；
3. 写清楚预期增益的数量级与判据——错了就承认 REFUTED，负结果也是结果。

## 分析纪律（F 阶段）

Perf 报告每条必须回答四问：**测了谁、如何得到这个数、它支持什么判断、
还有什么无法确定**。只有百分比或函数名不算分析。

## 验证纪律

- 优化建议按"每单位工作受限的机制"分章；同一技术只归一个主机制章；
- 多种原因均可能时标"待区分"，给出能区分它们的观测；
- 已拒绝、已回退的结果保留原状态与原因，不许事后解释掉。
