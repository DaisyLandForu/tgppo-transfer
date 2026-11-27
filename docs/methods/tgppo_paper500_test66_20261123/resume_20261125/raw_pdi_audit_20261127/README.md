# TGPPO fixed500：原始 PDI 复核（2026-11-27 UTC）

以父目录的 `raw_rows.csv` 为索引，逐文件读取并匹配了 **1,320 / 1,320 份 JSON 的 SHA-256**。冻结任务清单还核对了方法、实例、solver seed 和 job ID：66 实例 × 5 seeds × 4 方法，无重复、无缺项。仅离线读取和统计，未运行训练或求解。

## 难度与求解时限

- **官方 Excel 原分组：33 简单 / 32 困难。** 使用作者仓库固定提交 [`4f90ccd`](https://github.com/benmhamed-a/tgppo-aaai-26/commit/4f90ccddd7999779c93ff2425ca8dd056113a523) 的 [finished_instances.xlsx](https://github.com/benmhamed-a/tgppo-aaai-26/blob/4f90ccddd7999779c93ff2425ca8dd056113a523/plots_crc/finished_instances.xlsx) 和 [timelimit_instances.xlsx](https://github.com/benmhamed-a/tgppo-aaai-26/blob/4f90ccddd7999779c93ff2425ca8dd056113a523/plots_crc/timelimit_instances.xlsx)，共 2,600 条，8 方法 × 65 实例 × 5 seeds。下载件与本地作者镜像逐字节一致。
- **按状态重划：40 简单 / 25 困难。** 每个实例的 7 个非 Random 方法 × 5 seeds 均为 `optimal` 或 `infeasible` 才记为简单。这里采用论文的已知最优值 cutoff 设置，`infeasible` 表示完成 cutoff 证明，不意味着原始 MILP 不可行。7 个实例从困难移到简单：`map18`、`mine-166-5`、`neos-686190`、`neos-839859`、`ns1830653`、`roll3000`、`seymour1`；它们非 Random 全部完成，Random 合计有 28 次超时。其余 25 个困难实例各至少有一条非 Random 超时；其中 `neos12 / tree / seed 4` 另有 `unknown`，计为未完成，未改标为 `timelimit`。Random 只排除于分组规则，仍纳入方法统计。
- **未分类：`opm2-z7-s2`。** 两份作者工作簿都没有该实例的逐种子记录；20 条本地记录仍在完整 CSV，并另列于 [逐任务表](unclassified_opm2-z7-s2.csv)和[独立汇总](unclassified_summary.csv)。不纳入任何一套难度组。

[论文 §5.1–5.4](https://ojs.aaai.org/index.php/AAAI/article/download/39619/43580) 写明评测预算 3600 s（7200 s 用于早期数据筛选）；作者 [test.sh](https://github.com/benmhamed-a/tgppo-aaai-26/blob/4f90ccddd7999779c93ff2425ca8dd056113a523/code/scripts/test.sh#L60-L61) 设置 3600 s、外层单任务超时 3900 s，[test.py](https://github.com/benmhamed-a/tgppo-aaai-26/blob/4f90ccddd7999779c93ff2425ca8dd056113a523/code/test.py#L98-L102) 传入配置并由 [settings.py](https://github.com/benmhamed-a/tgppo-aaai-26/blob/4f90ccddd7999779c93ff2425ca8dd056113a523/code/project/utils/settings.py#L14) 设置 SCIP `limits/time`。两份 Excel 无逐任务时长、配置快照或界值轨迹，因而 40/25 是可验证的结束状态分组，不能逐项证明作者运行都在 3600 s 内结束。

工作簿也提供间接时限证据：`pigeon-10` 的 40 条记录全部为 `timelimit`。其中 35 条的最终相对 gap 约 0.111111；按 [SCIP 的 PDI gap 定义](https://www.scipopt.org/doc-7.0.1/html/stat_8c_source.php)，在界值有限、同号时对应约 10% 的积分 gap。PDI 除以该最终百分比得到 3600.166–3600.710 s，与一小时预算相符；只有 gap 恒定时该比值才等于实际用时。其余 5 条均来自 TGPPO，表中 gap 为 0，保留原值、不参与除法。[逐行证据](author_pigeon10_time_check.csv) · [全表 PDI 尺度检查](author_time_evidence.csv)。本地 JSON 则能直接核实：每条配置均为 3600 s，481 次 `timelimit` 的 SCIP 时间为 3600.000029–3602.386148 s；839 次完成证明均发生在 3600 s 内。

## 统计口径

- 简单组主指标为节点 SGM（shift=100），困难组为原始 PDI SGM（shift=0）。先对每个实例的 5 个 seed 计算 SGM，再以严格更低为胜、相等为平；胜率分母包含平局。总体 SGM 直接用全组实例 × seed，计算前不舍入。即使本地方法未证明完成，节点数也按实际消耗计入；因此简单组的节点 SGM 须结合证明率解释。
- 表中作者方法与作者 relpscost 比，本地方法与本地 relpscost 比。另在 [win_rates.csv](win_rates.csv) 和 [wins_by_instance.csv](wins_by_instance.csv) 提供跨来源参照（`reference_source`）及本地困难组修正 PDI 胜率。跨来源是描述性对照，不能当作同环境复现实验。
- 作者原始 PDI 直接使用 `Integral`；作者证明率用结束状态推得。Excel 缺少补尾和 3600 s 修正所需数据，修正 PDI 留空。对本地，原始值是 `primalDualIntegral`，全部 **恰等于** `pdi_native_raw_before_flush`；`pdi_native_complete_at_stop` 是补至实际停止时刻；修正值为 `pdi_horizon_midpoint`，对齐 3600 s，超限时采用已有测量区间的中点。证明率直接用 JSON 的 `proof_completed`；本批与“3600 s 内完成”计数相同。

## 官方 Excel：简单 33 / 困难 32

对应 [完整 CSV](summary_official_excel.csv)。胜列为赢的实例数 / 该组实例总数；证明列按任务计。

| 来源 / 方法 | 简单节点 SGM ↓ | 简单胜 | 困难原始 PDI SGM ↓ | 困难修正 PDI SGM ↓ | 困难原始 PDI 均值 ↓ | 困难证明 | 困难胜 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 作者 brant | 1,602.91 | 2/33 | 3,347.67 | — | 23,822.57 | 100/160（62.5%） | 8/32 |
| 作者 ltbrant | 1,484.65 | 3/33 | 2,776.06 | — | 20,085.77 | 113/160（70.6%） | 9/32 |
| 作者 pscost | 1,822.01 | 2/33 | 3,879.65 | — | 29,910.62 | 90/160（56.2%） | 5/32 |
| 作者 random | 4,787.13 | 2/33 | 10,404.71 | — | 38,065.35 | 15/160（9.4%） | 1/32 |
| 作者 relpscost | 731.37 | 基准 | 1,981.85 | — | 18,438.08 | 125/160（78.1%） | 基准 |
| 作者 tbrant | 1,318.33 | 3/33 | 2,922.72 | — | 18,367.52 | 112/160（70.0%） | 8/32 |
| 作者 tgppo | 1,588.71 | 6/33 | 2,945.33 | — | 14,748.09 | 82/160（51.2%） | 15/32 |
| 作者 tree | 1,671.27 | 3/33 | 2,939.30 | — | 22,693.01 | 98/160（61.3%） | 6/32 |
| 本地 relpscost | 622.41 | 基准 | 2,563.31 | 2,563.03 | 13,805.48 | 130/160（81.2%） | 基准 |
| 本地 B0 | 4,066.27 | 1/33 | 13,345.28 | 13,341.49 | 40,056.04 | 9/160（5.6%） | 3/32 |
| 本地 MLP | 4,958.40 | 2/33 | 11,629.96 | 11,628.86 | 35,037.64 | 21/160（13.1%） | 3/32 |
| 本地 MLP+BC | 3,334.02 | 2/33 | 8,636.82 | 8,636.08 | 35,563.29 | 44/160（27.5%） | 3/32 |

## 按状态重划：简单 40 / 困难 25

对应 [完整 CSV](summary_status_reclassified.csv)。胜列为赢的实例数 / 该组实例总数；证明列按任务计。

| 来源 / 方法 | 简单节点 SGM ↓ | 简单胜 | 困难原始 PDI SGM ↓ | 困难修正 PDI SGM ↓ | 困难原始 PDI 均值 ↓ | 困难证明 | 困难胜 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 作者 brant | 1,829.76 | 2/40 | 5,240.66 | — | 30,060.72 | 65/125（52.0%） | 5/25 |
| 作者 ltbrant | 1,730.98 | 3/40 | 4,180.41 | — | 25,371.61 | 78/125（62.4%） | 7/25 |
| 作者 pscost | 2,214.11 | 2/40 | 5,943.57 | — | 37,618.32 | 55/125（44.0%） | 4/25 |
| 作者 random | 8,489.72 | 2/40 | 11,852.75 | — | 44,302.27 | 8/125（6.4%） | 1/25 |
| 作者 relpscost | 779.73 | 基准 | 2,916.72 | — | 23,300.19 | 90/125（72.0%） | 基准 |
| 作者 tbrant | 1,498.59 | 3/40 | 4,560.75 | — | 23,185.32 | 77/125（61.6%） | 6/25 |
| 作者 tgppo | 2,084.57 | 6/40 | 4,945.70 | — | 18,585.33 | 47/125（37.6%） | 11/25 |
| 作者 tree | 1,942.74 | 3/40 | 4,475.29 | — | 28,641.31 | 63/125（50.4%） | 5/25 |
| 本地 relpscost | 679.73 | 基准 | 3,463.37 | 3,462.90 | 17,213.73 | 95/125（76.0%） | 基准 |
| 本地 B0 | 6,620.76 | 1/40 | 14,196.70 | 14,191.78 | 43,685.22 | 4/125（3.2%） | 3/25 |
| 本地 MLP | 8,018.02 | 2/40 | 12,856.45 | 12,855.09 | 39,459.73 | 11/125（8.8%） | 3/25 |
| 本地 MLP+BC | 4,872.48 | 2/40 | 10,609.91 | 10,608.86 | 41,669.84 | 19/125（15.2%） | 3/25 |

两套分组下，MLP+BC 的困难组原始 PDI SGM 都低于 B0 和 MLP，但都只赢本地 relpscost 3 个实例（3/32、3/25），而且算术平均 PDI 高于 MLP。四种本地方法的困难组 PDI SGM 经修正均略降，降幅范围为 0.0086%–0.0347%；困难组逐实例胜负不因改用修正 PDI 而变化。最大的单任务绝对变化为 B0 的 119.31 个 PDI 单位（百分点·秒）；见[按组差值](local_pdi_differences.csv)和[逐任务差值](local_pdi_task_differences.csv)。5 个 solver seed 是同一训练 seed 11 的求解重复。

## 独立核验

- [fixed500_raw_pdi.csv](fixed500_raw_pdi.csv)：1,320 条原始字段投影，含每条源 JSON 的路径与 SHA-256；[校验回执](verification.json)还记录索引、任务清单和投影自身的 SHA-256。
- [实例分组及结束状态反例](instance_groups.csv) · [作者表逐行转录](author_rows.csv) · [逐实例 5-seed 指标](instance_metrics.csv)。
- [recompute.py](recompute.py) 仅使用 Python 标准库。检出本目录后，在该目录运行：

  ```sh
  python recompute.py --out /tmp/fixed500-audit-recomputed
  ```

  它会校验两份作者原始工作簿并重建分组和汇总。如能访问源工作区，再加 `--raw-index ../raw_rows.csv --task-manifest /home/duweiyue25/tgppo-transfer/research/tgppo/experiments/paper500-test66-20261123/task_manifest.csv`，即可重读原始 JSON 并校验字节哈希。GitHub 附有用于重算的 CSV 和作者工作簿；约 365 MB 的本地原始 JSON 未随汇总上传，因此在网页端可独立重算统计，但若没有源工作区，不能重验源 JSON 的字节哈希。
