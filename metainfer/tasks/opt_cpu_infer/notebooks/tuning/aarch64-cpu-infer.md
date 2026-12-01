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
