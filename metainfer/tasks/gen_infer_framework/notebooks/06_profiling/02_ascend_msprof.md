# Ascend NPU Profiling 指南（torch_npu profiler + msprof）

> 关联 contracts: `00_contracts/profiling_contracts.md`
> 关联 notebooks: `06_profiling/01_pytorch_profiler.md`（GPU 版）、`00_contracts/ascend_platform_contract.md`
> 关联 phases: E (perf test) 产 trace；F (perf plan) 消费 trace。
> 状态：initial-validation，接口以目标 torch_npu / CANN 版本为准。

## 什么时候用、什么时候不用

与 GPU 版一致：

| 场景 | 用 profiler | 说明 |
|---|---|---|
| E 阶段跑稳态吞吐 | ✅ | 一次 benchmark 窗口抓一份 trace |
| F 阶段找瓶颈 | ✅（读，不写）| 看 NPU kernel 分布 |
| 首次启动、debug crash | ❌ | crash 与 perf 无关 |
| 单元测试 / correctness | ❌ | profiler 有开销，影响 latency |

判定：**只在代码能稳定跑完一个 benchmark 之后开 profiler**。

---

## 输出格式

两条互补路径：

1. **torch_npu profiler** → Chrome tracing JSON（与 GPU 版一致的 `.json.gz`）：

   ```python
   import torch, torch_npu
   import torch_npu.profiler as ntp
   from torch_npu.profiler import ProfilerActivity

   with ntp.profile(
       activities=[ProfilerActivity.CPU, ProfilerActivity.NPU],
       schedule=ntp.schedule(wait=1, warmup=1, active=3, repeat=1),
       on_trace_ready=ntp.tensorboard_trace_handler(out_dir),
       record_shapes=False,
   ) as prof:
       for _ in range(steps):
           forward()
           prof.step()
   ```

   trace 事件类别含 `cpu` 与 `npu`（NPU kernel + 设备侧同步）。

2. **msprof**（CANN 侧，含 AI Core 指标）：

   ```bash
   msprof --output=./prof --application="python serve.py"
   ```

   产物为 MindStudio Profiler 输出（timeline、算子耗时、AI Core 指标）。

打开方式：Chrome `chrome://tracing`、Perfetto UI（`https://ui.perfetto.dev/`，推荐大文件）。

---

## schedule 参数

`ntp.schedule(wait, warmup, active, repeat)` 语义与 `torch.profiler` 相同：

- `wait`：不采样，进入稳态；
- `warmup`：采样但丢弃；
- `active`：真正记录 N 个 step；
- 由 `prof.step()` 推进，建议每次 `forward()` 后 step 一次。

首次运行有算子编译/缓存开销，务必把 warmup 放在最前面。

---

## 关键排查点

- NPU kernel 分布：哪个算子占用最多设备时间；
- 主机侧 launch 间隔：是否有 NPU 空转（host-bound）；
- 设备同步：`torch.npu.synchronize()` 是否出现在热路径；
- 数据搬运：H2D/D2H 与 cache 更新是否被计入；
- 结合 `msprof` 的 AI Core 指标判断是计算受限还是搬运受限。

必须把观察与固定 benchmark 对应；不能从启动/权重加载 trace 推断稳态 decode。

---

## 陷阱

- **设备同步**：忘记 `torch.npu.synchronize()` 会导致计时偏小；
- **大文件**：`.json.gz` 可能很大，用 Perfetto 打开；
- **环境变量契约**：启用开关沿用 `00_contracts/profiling_contracts.md`（`METAINFER_PROFILE` 等），
  不要新增默认开启的 profiler；
- **多 Rank**：每 Rank 独立 artifact，文件名含 rank/pid/时间，避免覆盖。

## 测试

- profiler 关闭时零 artifact、性能与未集成一致；
- 开启时产生非空、可打开的 trace；
- 多 Rank 不互相覆盖；
- SIGTERM 时 `profiler.stop()` 被调用、artifact 可读；
- 缺 `msprof` / `torch_npu` 时正常服务，不阻塞。
