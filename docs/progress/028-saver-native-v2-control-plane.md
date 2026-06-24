# 028：SAVER-native v2控制面骨架

日期：2026-06-25

## 背景

上一阶段真实SAVERConnector v1已经跑通Qwen3-1.7B + vLLM端到端，并完成48配置benchmark。审计后确认，继续把功能堆在v1文件payload路径上会让系统更像LMCache插件或connector补丁，难以体现系统赛要求的自有三级存储系统。

本阶段开始落地SAVER-native v2：SAVER自己拥有catalog、movement、admission和policy控制面；LMCache后续只作为成熟数据面管线的可复用/可魔改来源。

## 本次改动

新增`src/saver/runtime/`：

- `catalog.py`：内容寻址KV对象目录，跟踪完整layer集合、tier、state、generation、pin_count。
- `movement.py`：GPU/CPU/SSD迁移任务队列，支持优先级、deadline、完成/失败统计。
- `admission.py`：store/load/demote准入门控，显式处理APC已覆盖命中、SSD队列预算和CPU压力。
- `policy_engine.py`：轻量在线策略接口，统一输出store/load/evict相关决策，保留后续替换FTRL/EG的稳定API。
- `runtime.py`：组合catalog、movement和policy的`SAVERRuntime` facade。

新增`src/saver/dataplane/lmcache_derived/`，作为后续LMCache Apache-2.0派生/适配代码的显式边界，便于比赛文档披露来源和增量贡献。

新增`src/integration/vllm/connector_v2.py`：

- `SAVERConnectorV2`作为v2入口。
- `src/runtime/proj21_lmcache_bench.py`新增`--connector-mode saver-v2`，可与`saver` v1并行对比。

修复`src/integration/vllm/async_saver.py`：

- 原实现向后台线程传入`[self._eviction._eviction_counter]`临时list，保存成功后只修改list元素，不会回写原计数器。
- 新实现改为保存成功回调，`SAVERConnector`在回调中更新`_eviction_counter`并同步记录runtime catalog。

## 测试

新增`tests/test_saver/test_runtime_control_plane.py`，覆盖：

- catalog只统计连续完整prefix；
- generation拒绝陈旧迁移完成；
- movement scheduler优先级和容量拒绝；
- admission在APC已覆盖时拒绝外部load；
- policy ghost feedback更新在线权重；
- runtime load plan和transition生命周期。

回归结果：

```bash
python -m py_compile src/saver/runtime/*.py src/integration/vllm/connector_v2.py src/runtime/proj21_lmcache_bench.py
python -m pytest tests/test_saver -q
python -m pytest -q
```

结果：

```text
tests/test_saver: 18 passed, 20 warnings
full pytest: 434 passed, 93 warnings
```

## 当前边界

v2目前是控制面和benchmark入口落地，不是最终性能版本：

- v2仍复用v1文件payload store；
- 还没有替换为LMCache-derived MemoryObj/GPU connector/CPU backend批量路径；
- 还没有完成`saver-v2`真实Qwen重复prefix smoke；
- SSD真实stage/demote/load路径仍未接入connector关键路径。

下一步应先跑`saver-v2`真实smoke，确认入口与v1等价；随后替换数据面热路径，避免逐block/layer `.pt` 小文件I/O成为核心瓶颈。
