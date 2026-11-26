# 三个分支策略 baseline 接入与预检报告

**日期：2026-11-25**  
**阶段：代码/环境/数据盘点、接口适配、有限 dry-run**  
**结论：三个方法均已通过小规模 SCIP 6.0.1 回调闭环检查；没有启动训练、专家数据采集或正式评测。**

## 1. 本阶段完成内容

建立了独立工作区 `research/branching-baselines/`。项目只保存适配器、运行配置和预检证据；原 TGPPO、T-BranT 和 Mamba-branching 代码与模型仍在各自目录中，通过路径引用。PyG 预检依赖和 Python 3.10 SCIP6 扩展放在 `.deps/`，已加入忽略规则，不会混入源码提交。

| 方法 | 源码/模型盘点 | 适配工作 | dry-run 结果 |
|---|---|---|---|
| TreeGate | T-BranT 目录中的 `TreeGatePolicy`；未找到训练权重 | 统一 25/8/53 特征契约；CPU 推理适配器；真实 SCIP6 分支回调 | `misc03`，12 节点上限；7 次回调、6 次策略前向，成功 |
| T-BranT | 官方 graph 配置为 `BranchFormer(graph=True, tree_gate=True)`；未找到权重或训练 HDF5 | 安装隔离 PyG 依赖；添加设备安全的 TreeGNN 兼容层；接入历史树、候选动作与 SCIP6 回调 | `misc03`，12 节点上限；8 次回调、7 次 T-BranT 前向，成功 |
| Mamba-branching | 找到冻结 checkpoint，epoch 50；hash 与选模记录相符 | 加入候选嵌入和 state/action 交替序列适配器；单独构建 Python 3.10 的 SCIP6/PySCIPOpt 1.4.9 绑定 | `misc03`，12 节点上限；8 次回调、7 次 Mamba 前向，成功 |

这些 dry-run 使用随机初始化权重（Mamba 使用已有冻结权重），节点数因主动设置的上限而停止。它们验证特征形状、模型前向、回调与 `branchVar` 接口，不是性能评测。Mamba 运行在没有 GPU 的当前主机上，使用 Mamba-1 的 PyTorch reference selective-scan；该路径不能用于估计部署延迟，也没有替代正式 GPU kernel 验证。

逐次结果见 [TreeGate SCIP smoke](SCIP_SMOKE.json)、[T-BranT SCIP smoke](TBRANT_SCIP6_SMOKE.json)、[Mamba checkpoint smoke](MAMBA_CHECKPOINT_SMOKE.json) 和 [Mamba SCIP smoke](MAMBA_SCIP6_SMOKE.json)。

## 2. 源码、环境与数据事实

### 源码和权重

- T-BranT/TreeGate 源码位于 `research/tgppo/setup/TBranT/`。官方 TreeGate 脚本参数为 hidden size 64、depth 5、`dim_reduce_factor=2`、`infimum=8`；T-BranT graph 脚本为 hidden size 80、8 heads、2 层，并启用 graph 与 TreeGate。T-BranT 原 TreeGNN 在 forward 中有硬编码 `.cuda()`；本项目通过局部 `DeviceSafeTreeGNN` 保持网络参数布局和图计算，但将临时边张量放到输入设备，不改原始文件。
- 在 T-BranT 源码树中没有找到 `.pt/.pth/.ckpt` 权重，也没有其训练脚本指向的 `train.h5/valid.h5/test.h5` 文件。
- Mamba checkpoint：`research/mamba-branching/runs/milp-s-seed0-20261027/training/il/epochs/epoch-0050-200ea864153b409e983bf211ed29559f.pt`，SHA256 为 `c1d1761e1085f8e7c92947a40d765d0d05e5a471bca618aa3fdc38e725ac2a74`。其原训练/验证划分是 19/8，并非本轮 25/66 目标协议。

### 环境

| 环境 | 版本/用途 | 预检状态 |
|---|---|---|
| `tgppo` | Python 3.8.20、Torch 1.13.1+cu117；现有自定义 PySCIPOpt 1.4.9 绑定 SCIP 6.0.1 | TreeGate、T-BranT 在此真实 SCIP6 回调运行通过 |
| `mamba-branching` | Python 3.10.20、Torch 2.2.2+cu118、Mamba-SSM 2.2.2、causal-conv1d 1.4.0；原环境 PySCIPOpt 4.3.0/SCIP 8.0.4 | Mamba checkpoint 加载与参考算子前向通过 |
| 项目 `.deps/` | PyG 2.3.1、torch-scatter 2.1.1；另有在 SCIP6 上构建的 Python 3.10/PySCIPOpt 1.4.9 扩展 | Mamba + 目标 SCIP6 的同进程回调通过；不改两个已有 Conda 环境 |

Python 3.10 SCIP6 扩展由 `research/tgppo/setup/TBranT/PySCIPOpt` 的自定义绑定源构建，链接当前 SCIP 6.0.1 库。编译日志存在旧版 PySCIPOpt 与 SCIP 头文件间的若干回调签名警告；本次所需的线性 MILP 求解、特征 getter、分支插件均已跑通。正式评测前仍应保留该兼容构建来源和编译器日志，不能把一次 smoke 视为整个旧绑定 API 的全面认证。

当前机器未暴露 `nvidia-smi`/GPU，因此没有验证 Mamba fused CUDA kernel 与 SCIP6 同进程工作，也没有测量 GPU 推理延迟。

### 数据

- 目标协议 MPS 数据审计：25 个训练实例、66 个测试实例均存在，manifest SHA256 全部匹配，详见 [ASSET_AUDIT.json](ASSET_AUDIT.json)。
- Mamba 当前正式运行下保留了 475 条专家轨迹 HDF5，覆盖其 19 个训练实例；这 19 个全部属于目标 25 训练集，和目标 66 测试集没有交集。
- 目标训练集还有 6 个实例没有可复用的 Mamba 轨迹：`30n20b8`、`cod105`、`comp21-2idx`、`rmatr200-p5`、`roi5alpha10n8`、`supportcase7`。现有轨迹包含 state、候选和动作，可支持后续 TreeGate 数据转换评估；它们不含 T-BranT 所需的 B&B 图历史，不能直接拼成 T-BranT graph 训练样本。

## 3. 正式评测前仍需决定/准备的事项

1. **统一训练覆盖与权重来源。** TreeGate、T-BranT 没有权重；Mamba 权重只用过 19 个训练实例。需决定是否将三者全部按目标 25 个训练实例重训，或将已有 Mamba 明确作为“19 实例外部预训练模型”。若统一训练，后者会需要补 6 个实例轨迹并重新训练。
2. **为 T-BranT 采集树图监督数据。** 现有 Mamba 轨迹不能恢复分支树的完整节点/边关系；需另建 T-BranT 图数据收集器，并将它的 HDF5 转换、标签、图边和 episode 划分单独核验。
3. **冻结根节点规则。** 当前 TGPPO 分支器在根节点也调用 Actor；T-BranT、TreeGate 与 Mamba 的上游评测路径在主方法中使用根节点 RELPSCOST。须先确定比较时保留各论文原始入口，还是给所有方法统一根节点策略，并更新协议；本阶段 smoke 的根处理只是接近上游入口，不是这个方法学决定。
4. **做真实 GPU 验证。** 在获配 V100/A100 的环境中，以同一 Python3.10 SCIP6 私有扩展跑短 Mamba CUDA kernel smoke；记录 GPU 型号、驱动、CUDA、torch、SCIP 与权重 hash。不要将 CPU reference kernel 时间写作部署成本。
5. **冻结统计与失败处理协议。** 固定 cutoff 来源、3600 秒上限、禁用 primal heuristics、seed 配对、失败/超时保留规则及 PDI 计算口径，然后才创建正式训练/评测脚本。

本阶段没有生成任何可汇报的求解性能结论，也没有改动 TGPPO 权重、训练轨迹、原模型源码或原 baseline 配置。

## 4. 复现预检

```bash
bash research/branching-baselines/scripts/run_preflight.sh --nodes 12 --seconds 20
```

入口先审计数据/权重/环境，然后依次跑 TreeGate、T-BranT、Mamba checkpoint 和 Mamba+SCIP6 的短 smoke；缺少隔离 PyG wheels 或 Python3.10 SCIP6 扩展时会在 `.deps/` 内准备。输出的 JSON 证据保存在 `docs/`。正式训练与全量评测入口尚未添加。
