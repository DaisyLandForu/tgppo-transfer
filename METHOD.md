# TGPPO 轻量分支方法与源码阅读入口

快照日期：2026-11-26 UTC。源码对应 `tgppo-transfer/research`。本仓库用于阅读和核对源码；复现实验还需要与各配置对应的实例、SCIP 6.0.1 及特征绑定、历史权重和运行环境。旧迁移说明保留其历史口径，当前结果从下表的固定500入口开始。

## 方法概览

TGPPO 在 SCIP 的分支定界过程中，为当前节点的分数变量候选打分。原结构复现 B0 用候选 Transformer、BiMatching 和 TreeGate。轻量 MLP 复用 25 维候选特征、8 维节点状态和 53 维 MIP 状态，并保留原 Critic，不新增历史序列输入。

MLP 给每个候选共享一套 LayerNorm 和 25→64→64 的 GELU 编码；节点与 MIP 状态拼接后，用 LayerNorm 和 61→64→64 的 GELU 编码。把当前节点的树状态编码与每个候选的编码拼接，由 128→64→32→1 的同一评分头输出分数。屏蔽填充位置后，在候选维做 softmax。MLP 约 24,493 个参数。SET 和 ISAB 是早期结构对照，没有纳入最终固定500主表。

MLP＋BC 首先用历史专家动作做行为克隆，按训练阶段记录的内部规则选初始化；固定500结果用随后 PPO 训练的第 500 回合 Actor，没有按 66 测试实例选终点。正式 PPO 采用逐完整 episode 的 GAE 与裁剪策略更新；H3 是训练代理奖励。部署只用 Actor，不用 Critic。历史持续专家交叉熵是独立实验，不能视作这里的 BC 初始化。

## 按这个顺序读代码

| 目的 | 路径 |
| --- | --- |
| MLP、SET、ISAB 与候选掩码 | [light_actor.py](tgppo/experiments/paper-trainmode-20261108/code/project/policy/light_actor.py) |
| 原结构 B0 与 Critic | [Actor](tgppo/experiments/paper-trainmode-20261108/code/project/policy/actor.py)；同目录的 Critic |
| BC 专家数据与训练入口 | [paper.py](tgppo/experiments/paper-aligned-20261106/code/paper.py)、[expert_data.py](tgppo/experiments/paper-aligned-20261106/code/expert_data.py)、[冻结配置](tgppo/experiments/paper-aligned-20261106/configs/protocol.json) |
| PPO 更新、线上采样、回报 | [agent.py](tgppo/experiments/paper-trainmode-20261108/code/project/agent/agent.py)、[online.py](tgppo/experiments/paper-trainmode-20261108/code/project/online.py)、[reward.py](tgppo/experiments/paper-trainmode-20261108/code/project/reward/reward.py) |
| 复现差异与设备恢复 | [训练协议差异](tgppo/experiments/paper-trainmode-20261108/docs/TRAINING_DIFFERENCES.md)、[设备续训入口](tgppo/experiments/paper-device-resume-20261116/README.md) |
| fixed500 冻结权重如何读取和配对 | [说明](tgppo/experiments/paper500-test66-20261123/README.md)、[执行](tgppo/experiments/paper500-test66-20261123/runner.py)、[汇总](tgppo/experiments/paper500-test66-20261123/analyze.py)、[中断恢复](tgppo/experiments/paper500-recovery-20261123/README.md) |
| fixed500 全量与难度分组的文字结论 | [完整续跑结果](docs/methods/tgppo_paper500_test66_20261123/resume_20261125/REPORT.md)、[按论文口径重算](docs/methods/tgppo_paper500_test66_20261123/resume_20261125/REANALYSIS_PAPER_METRICS.md) |
| 其他基线工程接入 | [TreeGate、T-BranT、Mamba 适配](branching-baselines/README.md)、[Mamba 历史复现](mamba-branching/README.md) |

主评测是 66 实例 × 5 求解种子 × 4 方法，SCIP 6.0.1、3600 秒、已知 cutoff，共 1320 条有效结果。三种学习方法只有一个独立训练种子（seed11）；求解种子不能替代训练重复。MLP＋BC 的平均 PDI 22160.79，低于本地 B0 的 25814.88，但高于 SCIP relpscost 的 9506.01。难度分组采用能核对的简单33、困难32、未标1；同时看平移几何均值、逐实例比较、算术均值与证明完成。历史测试已暴露，不能用这些结果为新方案挑参。

## 关联的教师路线

后续 OPD 教师源代码位于独立的 `tgppo_alter` 工作区。本仓库是 `tgppo-transfer` 的快照，不包含 OPD 实现。工作原理与实验阶段见 [TGPPO 方法与实验进度](https://chatgpt.com/space/page_20b619db263881918d83dc38ee7158e6)。当前固定500的 MLP＋BC 是教师路线的学生起点，当前 fixed500 主表不包含教师续训终点。
