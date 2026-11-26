# 500评测CPU续跑与资源监测

bash /home/duweiyue25/tgppo-transfer/research/tgppo/experiments/paper500-recovery-20261123/custom_resume.sh run --shard 1 --workers 8 --resume

每作业8CPU/64GiB/0GPU。4CPU/32GiB时改为--workers 4。沿用原1320清单、固定权重、3600/4200和配对恢复规则；不修改原冻结包。监测记录到原RUN/recovery-monitor，原汇总入口保持。整个Pod被杀时可能只有最后一次采样；不保证可确定平台根因。
