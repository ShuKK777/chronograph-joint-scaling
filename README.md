# ChronoGraph Joint Scaling

在 CN-800 面板上研究训练历史长度、GRU 容量与训练预算的交互。主指标为扣费后的相对效用，基线包含独立训练的 H1 单头。177 个配置、8 个配对种子，共 8,472 个年度训练单元，目标集群为 **8 台 Linux 服务器，每台 8 张 H20**。

[八机 SSH 完整教程](H20_SSH.md) · [实验方案](PROTOCOL.md) · [配置矩阵](matrix.csv) · [外推诊断](SCALING.md) · [输入清单](INPUTS.sha256)

## 快速启动

准备好下列条件后，只在控制机执行一次。控制机可以是其中一台 GPU 节点。

1. 八台机器能从控制机通过 SSH 非交互登录。每台都能在相同版本 Python、PyTorch CUDA、NumPy、pandas、Numba 下看到 8 张 H20。
2. 控制机准备与清单完全一致的 11 个 NumPy 数组，或配置有访问权限的 Hugging Face 数据集。代码仓库不包含行情。
3. 控制机结果目录建议预留至少 1 TB。非共享盘模式每台再预留 150–200 GB，控制机和每个节点都安装 rsync。

```bash
cp hosts.example hosts.txt
cp config.example.sh local.sh
# 编辑 hosts.txt 和 local.sh，按机器实际情况填写
bash start.sh check
bash start.sh
```

运行中用 `bash start.sh status` 查看进度。停止后用 `bash start.sh resume` 恢复已完成的年度单元。任务运行完成时输出目录包含 DONE、REPORT.md、contrasts.csv、summary.csv 和 extrapolation.csv。

## 实验范围

- 数据规模为 700、1,000、1,400、2,000 个信号日和全历史。五种基本取样加两种匹配输入日期覆盖的对照。
- 模型为 1×64、1×256、2×128、2×512、4×512、残差 4×512。直接读取 H1 为主，另在固定 2×128 上比较 OOF 融合。
- 同一优化轨迹保留 128、256、512、1,024、2,048 步、恰好 8 遍、等时三类对照。仅用过去验证年选择步数和混合比例。跨测试年度连续持仓。
- 三重交互和饱和幂函数外推分开检验。预设对比、年度诊断和区间以源码与协议为准。

本项目提供研究代码和调度脚本。CPU 人工测试和分片核查无法代替实际 64 卡运行。仓库未包含预训练模型、交易账户、真实主机名或 SSH 凭证。
