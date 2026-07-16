# MLT主机页C++快路径

本阶段用窄C++微内核替换MLT主机侧Python逐层/逐块pack与unpack，并加入源码摘要构建缓存、
`auto/on/off`回退语义、有界页锁定staging池及分阶段传输遥测。状态机、SSD事务、CUDA event
和vLLM生命周期仍由Python与现有主路径管理。

原生Linux微基准在1/8/32 blocks上取得pack 4.32/4.69/2.69倍、unpack
4.97/5.75/3.35倍加速；严格`mlt-mode=on`三级门禁18/18 exact，13项物理谓词全部通过。
2048/2 RPS诊断相对改造前单点吞吐提高约4.4%、goodput提高约12.4%，但SLO率仍只有
87.5%。4096/2 RPS点因单owner并发门禁未发生SSD promotion并判定失败，说明下一P0是
prefix容量预留、真实重算成本和有界多owner，而不是继续扩大C++替换范围。

完整架构、工件、数字和证据边界见
`docs/analysis/2026-07-17-native-cpu-fast-path.md`。
