# 设计

## 分层与所有权

DDL-SAVER 由数据层和策略层组成。vLLM 拥有 GPU/CPU allocator、ref count、free queue、物理槽和
真实 load/store；SAVER 不复制这些状态，只通过锁定版本 vLLM 的窄 hook 选择完整 KV group 的
keep/demote/drop，并管理 SSD、promotion、策略状态和物理遥测。

```text
请求与 vLLM 调度
       |
       v
GPU APC <---- CPU primary <----> SSD slab
   ^                |                  |
   +------ promotion / GPU load -------+
                    |
       last-copy 放置 + 双专家 Regret2
```

逻辑内容与物理槽分离。SAVER 直接把 vLLM 产生的 `OffloadKey` 当作不透明键，不从物理 block ID
派生策略身份。`SharedOffloadRegion` 是 CPU primary；SSD 使用当前 run 独占的固定槽 slab，每槽保存
原生 key、group、payload length 与 CRC32。完整批次发布后才能命中，load 先进入 staging，整组完成后
才提交 CPU 并由 vLLM 加载到 GPU。pending job、bytes、staging 和后台写均有固定上限。

promotion 先 pin 已就绪的 CPU 块；SSD 缺失块只有在完整 prefix 可预留时进入共享 flight。资源不足
直接 miss/recompute，最后 consumer 离开时取消未完成 flight。GPU load 完成后只发布真实物理事件，
catalog、文件或策略判断不算命中。

## 确定性放置与在线学习

正式 SAVER 组合为：

```text
last-copy 确定性放置
  -> 每 tier 的 LRU / reuse-prefix 完整计划
  -> Regret2 平滑加权仲裁
  -> manager 执行并回传 exact-applied
  -> clean request 提交 continuous-prefix 反馈
```

last-copy 先保护唯一的下层副本并闭合 source-slot 事务；已有确定答案的位置不交给学习器。剩余动作
由每个 tier 独立的 LRU 与 reuse-prefix 专家竞争。reuse-prefix 使用增量 resident index 生成完整、
合法、释放单位相同的 prefix-closure 计划，避免淘汰前驱后留下不可用后缀。index 只保存逻辑 group、
tier 与排序信息，不拥有物理槽。

正式反馈语义是 `continuous_prefix_v1`：主损失为动作造成的连续物理前缀截断，恢复成本仅作同主损失
时的次级信号。每个 tier 维护配对优势并随 clean feedback 老化；平滑加权轮转把优势转换为曝光份额，
平局或证据不足时选择 LRU。策略不读取未来、phase、scenario 或 tenant 标签。

## GPU hook

vLLM 补丁不替换 scheduler 或 cache manager。free queue 先产生可逐出候选，hook 只收到最旧 64 项内
的不透明 key、窗口位置和容量需求，返回 admission/victim 位置，再接收实际 applied 结果。未注册 hook、
单次需求超过窗口或无法完整释放时保持 vLLM 原行为；hybrid KV 模型走原生路径。CPU/SSD 可借助全局
resident index 选择完整 backing-safe group，GPU 始终受原生候选窗口约束。

## 基准系统与指标

正式 8+2 矩阵包含四个独立系统：

- `saver`：三级数据面、轻量单请求 preemption 和 LRU + reuse-prefix 双专家 Regret2；
- `lmcache`：LMCache 0.4.7 CPU/local-disk offload 对照；
- `native`：关闭 APC 的原生 GPU-only vLLM；
- `vllm_apc`：开启原生 APC 的 GPU-only vLLM，也是跨请求容量倍率分母。

每个系统、每个场景运行一条内嵌 progressive-capacity 窗口的长 trace。scorecard 从输入请求、输出、
formal events 和资源采样重算有效工作集、连续物理命中、吞吐、平均访问延迟与资源占用。跨请求有效
上下文扩展倍数相对同场景 vLLM APC；单请求 active-KV 倍率独立相对 native GPU-only，二者不相乘。

稳定策略接口见[策略合同](policy-contract.md)，场景和矩阵见[业务负载](business-workloads.md)，当前
已完成结果见[当前状态](current-status.md)。失败路线与退役实现只由 Git 保存。
