# 补丁应用失败的典型形态

`git apply`（本任务 apply 门用的机制）拒绝一个系列时，错误行几乎
总指向以下五类之一。诊断时先归类，再下结论：

| 形态 | 典型输出 | 含义 |
|---|---|---|
| 基线漂移 | `error: patch failed: file.c:123` / `does not apply` | 补丁的上下文和冻结 base 对不上 —— 系列基于别的父提交 |
| 顺序错误 | `error: file already exists` | 系列内部顺序不对，或前一个补丁没先应用 |
| 格式损坏 | `fatal: corrupt patch at line N` | mbox 被截断/改行尾（CRLF），不是语义问题 |
| 已应用 | `patch does not apply`（反向能 apply） | base 上已经有等价改动（cherry-pick 过） |
| 路径层级 | `error: <file>: No such file or directory` | 补丁带的 a/ b/ 前缀与树层级不匹配（-p1/-p2 问题） |

## 诊断纪律

- 永远用 `git apply --check -v3` 拿到**第一个被拒 hunk**，从它往后
  的报错都是连锁反应，不要修；
- 用 `git log -1 <base_commit>` 确认冻结基线确实是系列的预期父；
- 基线漂移是**契约问题**（human gate）：本任务不改补丁也不换基线，
  停下让人类决定系列到底针对哪个基线。
