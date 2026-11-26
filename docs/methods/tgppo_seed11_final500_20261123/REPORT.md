# seed11三个固定500模型：训练曲线与评测交接

核查日期：2026-11-23（北京时间）。新B0、MLP、MLP＋BC均已提交500个完整episode；固定actor-0500.pt与对应完整episode-0500.pt的配置、进度、哈希及Actor逐张量一致性已核验。三份Actor/Critic参数均有限，内存中无待更新transition。没有新增训练或SCIP求解。

## 完成情况与最后50个episode

| 模型 | episode | 非空PPO episode | 零决策episode | Critic MSE均值 | clip fraction均值 |
|---|---:|---:|---:|---:|---:|
| 新B0 | 500/500 | 480 | 20 | 21.144 | 0.00% |
| MLP | 500/500 | 480 | 20 | 18.697 | 1.89% |
| MLP＋BC | 500/500 | 480 | 20 | 17.941 | 1.21% |

每组20个零决策episode仍计入完整500预算；没有可学习的分支动作，因此480次非空episode更新不是丢失20轮。最后50个episode为451—500，各含48次非空更新。一次episode更新含多个AdamW minibatch步骤，不把480称为只有480个优化器步骤。

![训练曲线](01_training_curves.png)

浅线为单个非空episode指标，粗线为最近25次非空更新均值。按祖先副本的已提交游标接续完整1—500日志，核对三者训练任务顺序一致；MLP/BC在285处CPU→GPU续训用虚线标出。原11月18日330/458/462快照及图表保留，不被本次覆盖。

## 如何理解

**MLP和MLP＋BC有策略更新活动，价值误差较早期有改善，但训练曲线不能证明测试集PDI已经收敛或500一定优于200。** 两者480次非空更新中各有229次clip fraction非零；固定训练状态/标签会随策略与实例变化，PPO loss不是监督学习中必须单调下降的固定目标。候选数变化也影响绝对熵，不能单看熵给模型排序。

**新B0的弱响应没有因完成500而消失。** 480次非空更新的clip fraction全部为0；日志探针更新后距均匀分布TV最大2.44e-7，更新前后TV最大1.22e-7，全部低于1e-6。探针每次最多第一minibatch中的8个训练状态，并非独立评测或全状态核验；不能由此宣判作者论文网络普遍不可训练。沿用已记录的GAE/更新组织/微批/随机流/作者正式权重未核验等归因边界。

![B0部署模式训练探针](02_b0_policy_probes.png)

图中记录为0的TV显示在1e-12位置，方便对数坐标展示，不代表数学上的严格均匀证明。

## 已准备的完整评测

三个手动CPU Custom，每个22实例、440项；合计66实例×solver0—4×（新B0、MLP、MLP＋BC、新relpscost）＝1320项，每条件330项。单次SCIP3600秒、watchdog4200秒、Actor-only、无GPU或权重更新。只评固定500，不按测试挑里程碑。

默认每作业4CPU/32GiB，三个共96GiB；按上一轮实际耗时推算每个约53/60/56小时，排队和模型/硬件差异另计。若每作业8CPU/64GiB并加--workers 8，约27/30/31小时，三个共192GiB。完整五solver覆盖比之前单solver明显更耗时。

结构增量用同seed11的MLP对新B0，BC增量用MLP＋BC对MLP，整体及对relpscost另报。五个solver种子不能代替独立训练种子；保留历史测试暴露和MLP设备迁移边界。

启动命令与配置：[评测包README](../../../tgppo/experiments/paper500-test66-20261123/README.md)、[commands.txt](../../../tgppo/experiments/paper500-test66-20261123/commands.txt)。评测输出在同级`tgppo_paper500_test66_20261123/`，当前尚未启动，不能把本次训练曲线当作500测试结果。

来源：[CHECKPOINT_SNAPSHOT.json](CHECKPOINT_SNAPSHOT.json)、[metrics.csv](metrics.csv)、[ANALYSIS.json](ANALYSIS.json)、[analyze_curves.py](analyze_curves.py)。图另提供PDF/SVG。
