# HCCL / CANN Collective 封装

本文面向 Huawei Ascend / CANN 栈。具体 Header、符号、版本和功能必须由目标环境
Probe，不能假定某个 CANN 版本的 HCCL API 一定存在。

## 1. 抽象边界

模型层只依赖 `Collective` 接口，不包含厂商 Handle。实现至少提供 Broadcast、
AllReduce、AllGather、AllToAll、Barrier/Health Probe 和 Abort。Unsupported 操作在
初始化时暴露 Capabilities。

```cpp
struct CollectiveCapabilities {
  bool broadcast;
  bool all_reduce;
  bool all_gather;
  bool all_to_all;
  bool async_error_query;
};
```

## 2. 初始化

每个 Rank 先 `aclrtSetDevice` 选择设备、创建 Communication Stream，再通过
Rendezvous 交换 HCCL root info（rank table / 唯一 ID）并创建 Communicator。
初始化设置有限超时；任一 Rank 失败时所有已创建 Communicator 进入 Abort/Destroy
路径。Rank 0 监听 HTTP 之前必须完成小 Buffer Probe。

## 3. 顺序与类型

所有 Rank 按完全一致的 Sequence、Kind、Count、DType 和 Root 调用 Collective。
封装层记录递增 Sequence 和摘要，Hang 时可以比较最后成功记录。C++ DType 到 HCCL
DType 的映射集中维护；BF16/FP16 等类型只有 Compile/Runtime Probe 通过才启用。

## 4. Stream 与 Buffer

Collective 在调用方提供的 Communication Stream 上排队。Compute 结果通过 Event
等待，通信结果再通过 Event 交给 Compute。Buffer 在通信 Completion 前不得复用。
In-place/Out-of-place 语义必须与 HCCL API 匹配并有重叠检测。

## 5. 错误传播

同步返回值立即检查；异步错误在 Step 边界轮询。任意 Rank 检测错误后，先停止新
Step，记录首错，再 Abort Communicator 并通知 Launcher 协调退出。不能让其他 Rank
无限等待，也不能在错误后继续返回 HTTP 成功。

## 6. 共享主机安全

只使用卡片分配并通过 `ASCEND_RT_VISIBLE_DEVICES` 暴露的设备。不得 Reset 设备、
修改权限或终止未由当前 Launcher 创建的进程。端口/Rendezvous 冲突选择新资源，
不清理其他用户任务。

## 7. 测试

1/2/4 Rank 的 Broadcast、AllReduce 和 AllGather；非方形字节数和多 DType；故意
Count/Sequence 不一致的有界诊断；单 Rank 退出；Compute/Communication Event 依赖；
重复初始化/销毁；所有期望设备活动遥测。

平台与集合通信背景见 `platform/ascend_910b_hardware.md` 与
`01_framework_design/11_cmake_cann_toolchain.md`。
