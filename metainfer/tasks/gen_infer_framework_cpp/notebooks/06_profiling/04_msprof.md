# msprof 与 CANN 厂商 Profiler

## 1. 能力探测

启动前使用 `hardware_profile.json` 和只读 Probe 确认 `msprof` 及 CANN profiling
组件的实际路径与版本。工具不存在时保留内部 Trace 和设备 Event，不阻止服务；
不得下载或安装系统组件。

## 2. Range 设计

原生代码用 RAII Range 标记 Admission、Tokenize、Schedule、Prefill、Decode、Layer、
Attention、MLP、Collective、Sampling 和 Response。Range 名称稳定且包含 Step/Layer/
Rank 等小型标识，不能把 Prompt 或用户文本写入 Trace。

```cpp
class ProfileRange {
 public:
  explicit ProfileRange(std::string_view name);
  ~ProfileRange();
  ProfileRange(const ProfileRange&) = delete;
};
```

设备侧 Range 通过 CANN 的 profiling 标记接口（如 `aclprof` / MSPROF_TX 类接口）实现；
由 Compile/Runtime Capability 保护，禁用时编译为空操作。

## 3. 外部启动

Profiling 启用时，`serve.sh` 或 Oracle 可在原生 Binary 外包一层已探测 Profiler：

```bash
msprof --output=./prof --application="<原生可执行或 serve.sh>"
```

命令、Environment、Exit Code、Artifact 路径和工具版本写入 Manifest。不要把某个
上游 `msprof` 参数硬编码为所有 CANN 版本都支持。

## 4. 多 Rank 与退出

每 Rank 独立 Artifact，文件名含 Rank、PID 和时间。SIGTERM 先停止新工作，再结束
Profiler/Flush Artifact。父 Launcher 等待工具 Wrapper 和 Native Child，避免只杀
Wrapper 留下模型进程。

## 5. 分析

优先检查 Range 间空洞、Host Launch 间隔、H2D/D2H Memcpy、同步、Collective 和
Top Kernel，并用 `msprof` 的 AI Core 指标判断是 Cube-bound / Vector-bound 还是
搬运-bound。必须将观察与固定 Benchmark 对应；不能从一次启动/权重加载 Trace 推断
稳态 Decode。

## 6. 测试

Profiler 关闭零 Artifact；启用产生非空支持格式；Range 成对；多 Rank 不覆盖；
SIGTERM 可读；缺工具正常服务；Profiler 失败不泄漏 Child 进程。
