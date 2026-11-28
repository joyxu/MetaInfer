# dtbs_check 违例：阅读与归因

`make ARCH=arm64 dtbs_check` 用 dtschema 对 DTS 做两类检查：binding
匹配（每个节点要能挂上某个 compatible 的 schema）和属性校验。本任务
的 schema 门只关心**新增**违例：base 上已存在的违例是历史债务，不是
本系列引入的问题（回归门原则：只惩罚增量）。

## 违例的典型形态与归因

| 输出形态 | 含义 | 归因方向 |
|---|---|---|
| `... : (none)` / `failed to match any schema` | 节点没匹配到任何 binding | 新增 compatible 没有配套 binding，或节点挂错了父 |
| `unevaluated properties: ...` | 属性没被 schema 收编 | binding `additionalProperties` 收紧了，或补丁加了未声明的属性 |
| `missing properties: ...` / `required` | 必填属性缺失 | 新节点抄漏了 required 项（ranges、#address-cells 等） |
| unit-address / size-cells 报错 | 地址编码不一致 | 通常是把可寻址节点挂到了非可寻址父节点下 |

## 归因纪律

1. 先把违例行里的 worktree 前缀剥掉，与 base 运行的违例集做差；
2. 差集里的每一条都要能映射到补丁触碰的 binding 或 DTS 文件，映射
   不上的属于"无来由新违例"，如实记录，不许解释掉；
3. binding 修复属于"补丁本身的问题"（artifact 类发现）——本任务不改
   补丁，只归因。
