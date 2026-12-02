# aarch64 纯 CPU LLM 推理调优杠杆（llama.cpp）

面向大核数 aarch64 服务器（如 2 路 96 核、SMT、多 NUMA node）的 llama.cpp
CPU 后端优化。按 KPBot 瓶颈类组织；**一轮只动一个杠杆**，棘轮才有归因力。

## build 类（改 cmake 参数，零代码风险，先试这些）

| 杠杆 | 说明 | 风险 |
|---|---|---|
| `-DGGML_NATIVE=ON` | 让 ggml 用 `-mcpu=native` 编译，启用 DOTPROD/SVE 等。**上游默认 ON；如果基线构建是 OFF，这是第一优先** | 低 |
| `-DCMAKE_C_FLAGS="-mcpu=native+crypto+sve"` | 手动钉死 ISA（比 GGML_NATIVE 更显式） | 低 |
| `-DGGML_LLAMAFILE=OFF/ON` | matmul 内核选择之一，A/B 一下 | 低 |
| `-DGGML_CPU_KLEIDIAI=ON`（若有） | KleidiAI 微内核 | 中 |
| LTO（`-DCMAKE_INTERPROCEDURAL_OPTIMIZATION=ON`） | 跨模块内联 | 低 |
| `-DCMAKE_BUILD_TYPE=Release` 之上的 PGO | 收益中等但流程重 | 中 |

## parallel / scheduling 类（env.sh，零构建成本）

| 杠杆 | 说明 |
|---|---|
| 线程数再标定 | tg（decode）通常在远小于物理核数的线程数达峰，之后调度/同步开销反噬；实测找到峰值 |
| `numactl --cpunodebind=N --membind=N`（在 env.sh 里 export GGML_NUM_THREADS + 绑核包装） | 跨 NUMA 的权重访存是 tg 崩塌的常见根因；模型文件页缓存落位同一 node |
| `taskset` SMT 选择 | 优先物理核，避免同核 SMT 争用执行端口 |
| `GGML_NUM_THREADS` / `LLAMA_NUM_THREADS` 显式设定 | 避免默认=硬件线程数的过订阅 |

## memory 类

- 权重文件 mlock/预读：`vmtouch -t` 或 env 中 `GGML_MLOCK=1`，减少 decode 期的缺页；
- q4_k_m 已是 tg/内存折中；换量化档位属于"改变问题"而非优化，除非 hypothesis 明说。

## compute 类（patch，代码级）

- ggml 的 aarch64 matmul 内核（`ggml/src/ggml-cpu/ggml-cpu-quants.c` 等路径）
  有 DOTPROD/SVE 分支；热点在 `ggml_vec_dot_q4_0_q8_0` 系；
- patch 必须可 `git apply`、只动树内路径；先读 profile 证据再动手。

## 测量纪律

- 每轮一个变量；不接受"顺手多改"——ratchet 只对单变量增量有意义。
- llama-bench `-r 3` 的方差写在输出里；增益接近阈值时视为 INCONCLUSIVE 而非 accepted。

## 本机实测档案（2026-12-01 第一轮 3 迭代，全部有证据背书——从这里出发，别重试已否定的）

基线地板：tg128@32 = 196.42 t/s（困惑度 6.3423，ppl 容差锚）。机器：2s96c SMT，4 NUMA node。

### 已被测量否定的（负结果档案，禁止无新证据重试）

| 杠杆 | 实测 | 结论 |
|---|---|---|
| `GGML_NATIVE=ON`（ggml 原生探测） | 探测生成 clang 风格 `-march=...+nodotprod+noi8mm`，GCC 12 拒绝 → 构建必死 | 该路径在此主机不可用；要显式架构请用 `-DGGML_CPU_ARM_ARCH=<name>` + `NATIVE=OFF` 的 identity 配方 |
| 静态绑核（单 node 集中 / spread 两形态） | 真值 181.96 t/s，**劣于不绑 ~7.4%**（两形态皆负） | 内核自由调度胜过试过的静态放置 |
| "基线缺 dotprod/i8mm 内核" | system_info 实证基线二进制**已带** dotprod+i8mm+SVE 运行时派发 | 该前提不成立 |

### 已验证可行的构建配方（identity recipe）

`gcc 12.3.1 钉 + GGML_NATIVE=OFF + 基础参数` → 构建通过、困惑度漂移 **0.000%**。与基线同源工具链，是安全的候选基底。

### 环境级阻塞（契约/IT 层，非循环内杠杆）

- 主机 clang-17 已死（llvm-libs 17.0.6-45 与 clang 17.0.6-18 符号断裂，需 root 修复）；候选一律用 gcc。

### 下轮杠杆（按证据强度排序，摘自上轮报告 §6）

1. **memory/页放置——先做判别观测再选变体**：(A) 聚合带宽是墙 → `numactl --interleave=all`； (B) 页未收敛 → 绑核 + `--membind=0`。两者变体**相反**；判别法：`numastat -p <bench-pid>` 或 `/proc/<pid>/numa_maps` 在运行中途采样。技巧：env.sh 是 bench 前 source 的——可在其中起后台采样器（输出会随证据日志回流，不会污染表格解析）。
2. **parallel/SMT 共位探针**：绑核机制是 `GOMP_CPU_AFFINITY`（libgomp 读它）。上轮失败的是 1 worker/物理核；**2 worker/核 × 16 核**（SMT 兄弟对共位）未试过——若恢复基线速率则证实 MLP 假说。注意 GOMP_CPU_AFFINITY 是空格分隔 CPU 列表。
3. **build/armv8.6-a 钉**：`-DGGML_CPU_ARM_ARCH=armv8.6-a` + 显式扩展（sve2/bf16/lse），小先验，须过评审论证门槛。
4. 契约级观察（操作员决策）：32 线程可能已在 tg 峰值右侧；地板定义在 32，改它需人批。

### 解码的机制结论

decode 是权重流带宽/延迟受限（0.5B Q4 = 462MB/token 访存流），prefill 不是；基线的"散布 4 node"放置是推断（从未实测过基线的自然放置）。
