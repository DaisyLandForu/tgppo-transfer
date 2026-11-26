# seed11固定500：完整66实例、5个solver种子、三个CPU Custom

2026-11-23。三份固定第500 episode Actor已经从实际完成的训练目录核验并只读冻结：新B0、MLP、MLP＋BC，训练seed均为11。没有按测试结果挑checkpoint，不使用latest代替500。训练曲线见`research/docs/methods/tgppo_seed11_final500_20261123/REPORT.md`。

## 作业配置与启动

三个作业分别按实例分片，每个22实例、440项。每个实例的三个模型＋新relpscost都在同一作业内执行，覆盖solver seeds 0—4；全量为66×5×4＝1320项，每条件330项。不要把三个作业理解成各自只跑一个模型。

默认每作业 **4 CPU／32 GiB／0 GPU**，三个共12 CPU／96 GiB。CPU型号不限；镜像、Conda和共享盘沿用此前成功的CPU评测环境。每条命令单独填入一个Custom作业：

```bash
bash /home/duweiyue25/tgppo-transfer/research/tgppo/experiments/paper500-test66-20261123/custom_job.sh run --shard 0 --resume
```

```bash
bash /home/duweiyue25/tgppo-transfer/research/tgppo/experiments/paper500-test66-20261123/custom_job.sh run --shard 1 --resume
```

```bash
bash /home/duweiyue25/tgppo-transfer/research/tgppo/experiments/paper500-test66-20261123/custom_job.sh run --shard 2 --resume
```

`--resume`兼容首次启动和中断恢复；再次提交原命令即可。每分片独占执行锁，不能重复并发提交同一分片。结构化配置在`custom_jobs.json`，可复制命令在`commands.txt`。

资源充裕时，每作业改申请 **8 CPU／64 GiB／0 GPU**，并在上述三条命令各追加`--workers 8`，三个共24 CPU／192 GiB。仅增加CPU申请量不会自动增加worker数。默认四worker和可选八worker都让每次SCIP求解及Actor推理使用单线程，只并行独立评测项，不改变权重或求解协议。

## 耗时与执行范围

用上一轮200/solver0的真实worker耗时映射到本轮分片估算：

| 配置 | shard0 | shard1 | shard2 | 建议预留 |
|---|---:|---:|---:|---|
| 4CPU／32GiB，4worker | 约53小时 | 约60小时 | 约56小时 | 通常按50—70小时安排；平台需填时限可给7天 |
| 8CPU／64GiB，8worker | 约27小时 | 约30小时 | 约31小时 | 通常按30—40小时安排；平台需填时限可给4天 |

这只是历史吞吐外推，不含排队；500模型、其他solver种子及CPU型号会改变耗时。每项仍是SCIP3600秒、异常watchdog4200秒。若全部触顶，4worker三分片纯搜索排程110／110／125小时，watchdog窗口约128／128／146小时；8worker为55／55／73小时、约64／64／85小时，另计准备开销。脚本没有累计48小时等总墙时停止规则。估计依据见`RUNTIME_ESTIMATE.json`。

普通项每worker地址空间上限6GiB；`mspp16`的20项在分片2独立串行、单worker24GiB，先等普通池全部退出。它仍按3600秒评测，没有删除难例、截候选或缩短时限。内存限制可能导致显式失败，失败不会当作合法超时或从主表剔除。

## 保存、恢复与汇总

共享盘上逐项原子保存到`research/tgppo/runs/paper500-test66-20261123/shard-*/attempts/*/raw`，launcher日志位于同RUN的`launcher-logs`。已完成的四方法“实例×solver种子”面板可保留；同环境未完成面板接着补缺项，换CPU／主机／核心／软件环境则为该未完成面板重新配齐四方法，保留旧attempt。取最早有效结果，不按输赢挑结果。不自动重试、扩种子、训练或停止原作业。

查看进度及最终汇总均不启动求解：

```bash
bash /home/duweiyue25/tgppo-transfer/research/tgppo/experiments/paper500-test66-20261123/custom_job.sh status
bash /home/duweiyue25/tgppo-transfer/research/tgppo/experiments/paper500-test66-20261123/custom_job.sh summarize
```

最后一个作业完成时自动汇总到`research/docs/methods/tgppo_paper500_test66_20261123/`。不足1320项时只有进度、不发布全量排名。全部齐全后输出REPORT、summary、paired、independent_effects、instance_metrics、paper_subset_metrics、paper_dominance、raw_rows及results.json。

主对照：MLP−新B0为结构增量，MLP＋BC−MLP为BC初始化增量，MLP＋BC−新B0为整体增量，并分别对relpscost配对。报告全66 PDI／证明率／PAR-2／部署成本，另列作者固定easy33节点SGM(shift100)、hard32 PDI SGM(shift0)，先在实例内汇总五种子再算实例胜率。缺分组的opm2-z7-s2继续纳入完整66，不根据本轮表现重新分easy/hard。

五个solver种子仍只对应一份训练seed11权重，不构成跨训练种子验证。数据有历史测试暴露，不称全新盲测；当前基线保留标准GAE、逐episode与微批实现差异，不冒充作者最终运行产物。MLP类GPU→CPU→GPU续训来源保留。Actor决策路径ms包含输入转换、检查、网络与动作采样，不等于纯forward或端到端求解倍数。评测不加载Critic，不更新权重。

本次仅准备冻结清单、曲线和离线检查；Custom由用户手动申请。完成本轮评测后分析并提交报告，不自动进入下一阶段。
