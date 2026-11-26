# TGPPO Transfer

`tgppo-transfer/research` 的方法与源码快照，供在 GitHub 或 ChatGPT 里阅读。先打开 [METHOD.md](METHOD.md)，再沿文件链接查看模型、训练及评测实现。完整实验明细见同账号下的 [TGPPO 方法与实验进度](https://chatgpt.com/space/page_20b619db263881918d83dc38ee7158e6)。

- `tgppo/repo/`：保留的上游参考实现。
- `tgppo/experiments/`：项目实验源码和配置；含轻量 Actor、BC／PPO、固定检查点对照和恢复工具。
- `tgppo/setup/PySCIPOpt/`、实验目录内 `metrics_binding/`：有代表性的 PySCIPOpt 与项目度量绑定源码。第三方依赖和来源版本见 `tgppo/setup/source_versions.json`。
- `branching-baselines/` 与 `mamba-branching/`：适配和复现代码。
- `SOURCE_MANIFEST.json`：从本地源直接复制的文件清单及 SHA-256。

本快照保留文本源码、配置和指定说明。权重、轨迹、原始日志、实例文件、环境与构建产物留在原工作区。某些运行配置保留采集时的本地路径，换机器需重新指定数据和绑定，不能直接拿快照的历史命令启动正式实验。
