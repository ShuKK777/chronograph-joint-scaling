# 在 8 台 Linux 服务器上启动 ChronoGraph Joint Scaling

本教程适用于 **8 台机器 × 每台 8 张 H20，共 64 张卡**。脚本会启动 64 个独立训练进程，并按架构耗时估计平衡各节点工作量。无需 DDP、NCCL 跨机同步或手工拆分种子。一台只有 1 张 H20 的八机集群不能直接使用当前配置。

## 1　规划控制机、数据和空间

选定一台控制机。可以直接使用第一台 GPU 服务器，此时控制机也要能 SSH 登录自身。只在控制机执行总启动命令。控制机与工作机建议使用同一 Linux 用户或具有相同目录访问权限的用户。

|检查项|共享文件系统|各机独立磁盘|
|---|---|---|
|代码和输入|八台可见相同绝对路径|控制机自动 rsync 分发|
|控制机或共享输出空间|建议至少 1 TB|控制机建议至少 1 TB|
|每台本地空间|留出环境及临时缓存|建议 150–200 GB，若控制机也是工作机还要叠加汇总空间|
|网络传输|主要是共享存储读写|每台约 3.6 GiB 输入，最后合计约 0.7 TB 分片回传|
|回测|每台负责一个种子|全部分片收齐后由控制机 CPU 汇总，默认 4 进程|

训练节点建议 128 GB 以上主存。全量耗时受 GPU 吞吐、作业负载、共享盘和回传速度影响。先用首批完成的任务估算。不要把不同 GPU 型号的等时预算合并。

## 2　准备代码和执行环境

在控制机从公开仓库克隆，或直接解压同版本代码包。以下示例以控制机的 `$HOME` 为工作目录。

```bash
cd "$HOME"
git clone https://github.com/ShuKK777/chronograph-joint-scaling.git
cd chronograph-joint-scaling
cp hosts.example hosts.txt
cp config.example.sh local.sh
```

离线代码包的目录名为 chronograph-joint-scaling。使用离线包时以解压替代 git clone。记录代码提交号或压缩包哈希，整个任务使用同一份代码。

每台机器需要 Bash、Python、可用的 H20 CUDA 驱动、能识别 H20 的 PyTorch CUDA 版本、OpenSSH、GNU coreutils、flock 和 rsync。控制机建议安装 tmux。优先使用集群提供的兼容 PyTorch 镜像，固定同一镜像或环境，推荐 Python 3.10。原始研究环境为 NVIDIA PyTorch 2.3 开发构建及 CUDA 12.4。requirements.txt 固定主要科学计算包，不安装或替换 PyTorch。

在控制机和工作机的目标环境中执行以下检查。已有兼容环境可以跳过安装。若使用共享环境，依赖只需装一次。独立磁盘模式也可在控制机把 requirements.txt 分发到已有的各节点环境，见下一节。

```bash
python -m pip install -r requirements.txt
python -m pip check
python -c 'import torch,numpy,pandas,numba; print(torch.__version__,torch.version.cuda,numpy.__version__,pandas.__version__,numba.__version__)'
nvidia-smi --query-gpu=index,name,memory.free,utilization.gpu --format=csv
```

如果控制机不承担 GPU 任务，可以使用 CPU PyTorch 做检查与结果汇总。八台工作机的 Python、PyTorch、CUDA 构建、NumPy、pandas、Numba 版本须一致。确认 8 张卡均可供本作业使用，脚本不会停止其他作业。不要开启 PYTHONOPTIMIZE 或使用 python -O，因为审计会用到断言。

## 3　配置八个 SSH 别名

在控制机的 ~/.ssh/config 为每个节点建立别名。例如下面的 h20-01。其余七个按相同形式填写各自的真实地址、端口、用户名、私钥路径或跳板机信息。示例地址仅用于说明。

```sshconfig
Host h20-01
    HostName 192.0.2.11
    User researcher
    Port 22
    IdentityFile ~/.ssh/id_ed25519
    IdentitiesOnly yes
```

在 hosts.txt 中按固定顺序填写 8 个不同别名，每行一个，第一行为 rank 0。没有自定义端口时也可写成 user@hostname。不要把密码、私钥、令牌或端口号放进 hosts.txt。

```text
h20-01
h20-02
h20-03
h20-04
h20-05
h20-06
h20-07
h20-08
```

首次连接先逐台核对主机指纹。密钥如有口令，使用 ssh-agent。之后执行非交互检查，以下循环使用默认不含注释的八行 hosts.txt。

```bash
while read -r host; do
  ssh -n -o BatchMode=yes -o ConnectTimeout=15 "$host" 'hostname && nvidia-smi -L && command -v flock && command -v rsync'
done < hosts.txt
```

若八台均已安装同一 PyTorch 虚拟环境，但没有配置其他包，可从控制机批量补齐依赖。把激活脚本路径换成实际值。共享同一虚拟环境时不要重复执行。

```bash
while read -r host; do
  ssh -n "$host" 'mkdir -p "$HOME/joint-setup"'
  scp requirements.txt "$host:joint-setup/requirements.txt"
  ssh -n "$host" 'bash -lc "source /opt/venvs/joint/bin/activate && python -m pip install -r ~/joint-setup/requirements.txt && python -m pip check"'
done < hosts.txt
```

## 4　选择一种数据准备方式

**本地输入包**。把 joint-inputs.tar.gz 和对应的 .sha256 文件放到控制机同一目录。压缩包内的顶层文件夹为 inputs，目标使用新的空目录。只将获准使用的输入分发到获授权的工作机。

```bash
cd /path/to/downloads
sha256sum -c joint-inputs.tar.gz.sha256
mkdir -p "$HOME/joint-inputs"
tar -xzf joint-inputs.tar.gz --strip-components=1 -C "$HOME/joint-inputs"
cd "$HOME/chronograph-joint-scaling"
(cd "$HOME/joint-inputs" && sha256sum -c "$HOME/chronograph-joint-scaling/INPUTS.sha256")
```

**Hugging Face**。如果已有托管相同 11 个数组的数据集，在 local.sh 填写 HF_DATASET 和可选的具体提交 HF_REVISION，DATA_DIR 指向本机可写的缓存目录。公开可下载的数据集无需登录。受限数据集只需在控制机使用有访问权限的账号完成 hf auth login。启动器优先使用本地输入，缺少数组时通过 snapshot_download 拉取清单中的文件，随后按 SHA-256 校验。只有说明文档或示例数组的数据仓库不能代替这些输入。

应有的目录结构如下。

```text
$DATA_DIR/
├── cn/
│   ├── X.npy
│   ├── dates.npy
│   ├── execution.npy
│   ├── mask.npy
│   ├── pnl.npy
│   ├── pool.npy
│   ├── risk.npy
│   ├── state.npy
│   └── y.npy
└── bank/
    ├── labels.npy
    └── valid.npy
```

## 5　填写控制机 local.sh

```bash
export DATA_DIR="$HOME/joint-inputs"
export OUTPUT_DIR="$HOME/joint-results/run01"
export REMOTE_BASE="joint-worker/run01"
export CPU_JOBS=4
# 如果 SSH 登录后默认环境无法调用正确的 python，则设置各机相同的激活脚本路径
# export REMOTE_ENV="/opt/venvs/joint/bin/activate"
# 如需强制走独立磁盘分发路径，可设置
# export FORCE_RSYNC=1
```

REMOTE_BASE 可以是相对远端主目录的路径或简单绝对路径，不能含空格、波浪号或 ..。输出目录和远端目录必须与其他实验隔离。local.sh、hosts.txt 已加入 .gitignore，远程分发也不会复制它们。所有节点的激活脚本须支持在非交互 bash 中运行。若使用 Conda，可在各机相同路径准备一个小脚本，先 source 对应的 conda.sh 再 conda activate，令 REMOTE_ENV 指向它。

## 6　先检查，再一键启动

```bash
cd "$HOME/chronograph-joint-scaling"
bash start.sh check
```

正常时会通过人工测试、分片核验、11 个文件的哈希检查、八台节点环境检查，并显示 Verified 64 H20s 和 shared 或 rsync。检查阶段不训练。若 OUTPUT_DIR 已有 DONE，脚本视其为完成的运行，新实验请先换目录。

推荐在控制机使用 tmux。以下启动一次即可，不要在八台机器各执行一次。

```bash
tmux new -s joint64
cd "$HOME/chronograph-joint-scaling"
set -o pipefail
bash start.sh 2>&1 | tee -a "$HOME/joint64.log"
```

按 Ctrl+B，再按 D 退出前台，保留 tmux 会话。重新连接用 `tmux attach -t joint64`。建议提前确认 SSH 作业的运行时长和存储配额足够，且计算平台允许直接在节点使用这些 GPU。

## 7　看进度、恢复、验收

```bash
cd "$HOME/chronograph-joint-scaling"
bash start.sh status
tail -n 40 "$HOME/joint64.log"
```

共享盘模式直接读取记录。独立盘模式由控制机通过 SSH 查询各节点的已提交单元数。训练中可在某个节点执行 nvidia-smi。使用默认远端路径时，查看 rank 0 日志的示例如下。

```bash
ssh h20-01 'tail -n 4 joint-worker/run01/node-0/out/logs/node-0-*/train_0.log'
```

中断后先确认旧任务已停止，保持 hosts.txt 顺序、代码、软件版本、数据和输出路径不变，执行 `bash start.sh resume`。恢复会跳过已原子提交的完整年度单元，中途未完成的一次年度训练从头重跑。不要删除锁文件或伪造完成标记。独立盘模式会在全体训练完成后回收分片，H100 数据不要混入 H20 输出目录。

```bash
source local.sh
test -f "$OUTPUT_DIR/DONE" && echo "全部完成"
ls "$OUTPUT_DIR"/{REPORT.md,summary.csv,contrasts.csv,yearly.csv,validation_capacity.csv,extrapolation.csv}
```

|产物|如何使用|
|---|---|
|REPORT.md|预设交互检验、预算和容量对照|
|contrasts.csv|筛选 ABC_4x512_1x64_k4 和 ABC_4x512_1x64_k1，查看同时区间|
|summary.csv、yearly.csv、seeds.csv|检查效用、主动风险扣减、换手、IC、表示秩、逐年度与种子稳定性|
|validation_capacity.csv、capacity_counts.csv|核查前一年验证选出的容量分布|
|extrapolation.csv、extrapolation_detail.csv|比较饱和幂函数与均值、末点和对数线性基线的留出规模误差|

三重交互为正仍需核实大模型绝对效用是否改善。只看拟合曲线无法判断是否有可外推的 Scaling Law。

## 8　常见问题

|现象|检查步骤|
|---|---|
|Permission denied 或 SSH 一直等待|从控制机逐台执行 ssh -o BatchMode=yes，核对公钥、主机指纹、端口、跳板和 ssh-agent|
|非交互 SSH 找不到 python|设置 REMOTE_ENV，核对激活后 python 路径及 CUDA 版本|
|设备不足或 UUID 重复|排查重复别名、容器 GPU 映射、CUDA_VISIBLE_DEVICES 以及单节点 GPU 数量|
|输入校验失败|确认 DATA_DIR 没有多套一层 inputs，重新获取损坏文件，保留原 SHA-256 清单|
|rsync 失败或空间不足|检查路径权限和 df -h，在同一目录重试，保留远端已完成分片|
|某张卡显存不足|先检查共用 GPU 的其他进程与配额。若必须调微批，统一修改全部配置，并改用全新实验目录|
|训练已显示 8472 但没有 DONE|检查分片回传、CPU 回测和汇总日志。只有 DONE 和报告齐全才是完成|
