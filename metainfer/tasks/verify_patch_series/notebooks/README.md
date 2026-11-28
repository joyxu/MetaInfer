# verify-patch-series notebooks (starter set)

本目录是该任务的知识库（generator 资产）。起步集刻意小而精：每篇都对应
一个具体的验证环节。**路由权威在 `routing.yaml`** —— 新增文档必须人工
登记（先候选、后人工评审晋升，禁止自动入库）。

增长规则（外循环）：

1. 某轮运行暴露了路由/剧本覆盖不了的失败形状 → 监控器产出
   `candidate_only` 学习候选；
2. 人工评审 + 独立复现后，晋升为新 notebook 或新的 failure route；
3. 同步更新 `routing.yaml` 与 `metainfer/tasks/verify_patch_series/tests/`
   中的路由测试。

## 当前文档

| 文档 | 用途 |
|---|---|
| `validation/dtbs_check.md` | dtbs_check 违例的阅读与归因 |
| `validation/git_apply.md` | 补丁应用失败的典型形态 |
| `process/attribution.md` | 问题由来考古的标准操作（git log -S 等） |
