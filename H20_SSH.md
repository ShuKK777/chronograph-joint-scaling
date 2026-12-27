# 在 9 台 Linux 服务器上启动多市场 Joint Scaling

本教程适用于 **9 台机器 × 每台 8 张 H20，共 72 张卡**。脚本会启动 72 个独立训练进程，并按架构耗时估计平衡各节点工作量。无需 DDP、NCCL 跨机同步或手工拆分种子。一台只有 1 张 H20 的九机集群不能直接使用当前配置。

示例配置默认运行 indices 与 indices_close 两组，设置 STUDIES=all 时执行六组，每组跑完并汇总后启动下一组。[多市场实验设计](MARKETS.md) 包含抽样、预算、信号时点和结果判据。原单市场配置和输入包不能直接复用。请选择新的代码目录、缓存及输出目录。

**本次重新分片**。每台仍有 8 个配对种子。9 台工作机分别承担每个种子的一部分年度配置，跨年轮换分片以均衡负荷。共享盘模式由前 8 台各汇总一个种子，第九台参与训练和完成同步。独立磁盘模式由控制机收齐全部 9 份再按 8 个种子评分。总更新量和实验数量不随节点数增加。

首次迁移请使用新的 DATA_DIR、OUTPUT_DIR 和 REMOTE_BASE，保留原 8 台任务目录。需要在此版本上新建八机任务时，把 JOINT_NODES 设为 8，主机列表也改成 8 行。同一实验启动后不能更改节点数、主机顺序或代码。使用原 8 台的断点请保留原代码与原数据。默认两个指数实验的 3,360 个年度拟合在七个股票池产生评价，新增两个千股池只用于迁移。

## 1　规划控制机、数据和空间

选定一台控制机。可以直接使用第一台 GPU 服务器，此时控制机也要能 SSH 登录自身。只在控制机执行总启动命令。控制机与工作机建议使用同一 Linux 用户或具有相同目录访问权限的用户。

|检查项|共享文件系统|各机独立磁盘|
|---|---|---|
|代码和输入|九台可见相同绝对路径|控制机自动 rsync 分发|
|控制机或共享输出空间|建议至少 3 TB|控制机建议至少 3 TB|
|每台本地空间|留出环境及临时缓存|建议 400–500 GB，若控制机也是工作机还要叠加汇总空间|
|网络传输|主要是共享存储读写|每台每组约 7.6 GiB 输入，六次分组回传，建议按 2 TB 规划总传输|
|回测|前八台各负责一个种子|全部分片收齐后由控制机 CPU 汇总，默认 4 进程|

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

推荐使用独立虚拟环境，按 requirements.txt 更新 filelock 以避免旧版锁库清理时的异常提示。每台机器需要 Bash、Python、可用的 H20 CUDA 驱动、能识别 H20 的 PyTorch CUDA 版本、OpenSSH、GNU coreutils、flock 和 rsync。控制机建议安装 tmux。优先使用集群提供的兼容 PyTorch 镜像，固定同一镜像或环境，推荐 Python 3.10。原始研究环境为 NVIDIA PyTorch 2.3 开发构建及 CUDA 12.4。requirements.txt 固定主要科学计算包，不安装或替换 PyTorch。

在控制机和工作机的目标环境中执行以下检查。已有兼容环境可以跳过安装。若使用共享环境，依赖只需装一次。独立磁盘模式也可在控制机把 requirements.txt 分发到已有的各节点环境，见下一节。

```bash
python -m pip install -r requirements.txt
python -m pip check
python -c 'import torch,numpy,pandas,numba; print(torch.__version__,torch.version.cuda,numpy.__version__,pandas.__version__,numba.__version__)'
nvidia-smi --query-gpu=index,name,memory.free,utilization.gpu --format=csv
```

如果控制机不承担 GPU 任务，可以使用 CPU PyTorch 做检查与结果汇总。九台工作机的 Python、PyTorch、CUDA 构建、NumPy、pandas、Numba 版本须一致。确认 8 张卡均可供本作业使用，脚本不会停止其他作业。不要开启 PYTHONOPTIMIZE 或使用 python -O，因为审计会用到断言。

## 3　配置九个 SSH 别名

在控制机的 ~/.ssh/config 为每个节点建立别名。例如下面的 h20-01。其余七个按相同形式填写各自的真实地址、端口、用户名、私钥路径或跳板机信息。示例地址仅用于说明。

```sshconfig
Host h20-01
    HostName 192.0.2.11
    User researcher
    Port 22
    IdentityFile ~/.ssh/id_ed25519
    IdentitiesOnly yes
```

在 hosts.txt 中按固定顺序填写 9 个不同别名，每行一个，第一行为 rank 0。没有自定义端口时也可写成 user@hostname。不要把密码、私钥、令牌或端口号放进 hosts.txt。

```text
h20-01
h20-02
h20-03
h20-04
h20-05
h20-06
h20-07
h20-08
h20-09
```

首次连接先逐台核对主机指纹。密钥如有口令，使用 ssh-agent。之后执行非交互检查，以下循环使用默认不含注释的九行 hosts.txt。

```bash
while read -r host; do
  ssh -n -o BatchMode=yes -o ConnectTimeout=15 "$host" 'hostname && nvidia-smi -L && command -v flock && command -v rsync'
done < hosts.txt
```

若九台均已安装同一 PyTorch 虚拟环境，但没有配置其他包，可从控制机批量补齐依赖。把激活脚本路径换成实际值。共享同一虚拟环境时不要重复执行。

```bash
while read -r host; do
  ssh -n "$host" 'mkdir -p "$HOME/joint-setup"'
  scp requirements.txt "$host:joint-setup/requirements.txt"
  ssh -n "$host" 'bash -lc "source /opt/venvs/joint/bin/activate && python -m pip install -r ~/joint-setup/requirements.txt && python -m pip check"'
done < hosts.txt
```

## 4　选择一种数据准备方式

**从私有 Hugging Face 仓库加载**。只有控制机需要登录。先在当前环境完成授权，设置数据集名和包含三市场和指数面板的完整提交号，写入 local.sh。仅把仓库标识和版本写入文件，令牌只在官方提示中输入。示例中的占位符请换成实际值。

```bash
hf auth login
hf auth whoami
cat >> local.sh <<'CONFIG'
export HF_DATASET="owner/dataset"
export HF_REVISION="full-commit-sha"
CONFIG
```

启动检查时会自动拉取文件并校验。新版本需要 109 项文件，约 7.6 GiB。受限网络下可以先在有权限的控制机运行 `source local.sh && source env.sh && python -B fetch.py`，随后把 DATA_DIR 安全同步到目标控制机。本机已有数据时跳过登录，直接将 DATA_DIR 指向同时包含 cn、bank、us_equities、us_etf、csi800、sp500、csi1000、sp1000 与 features.json 的目录，并保留私有仓库根目录的 INPUTS.sha256。离线复用时请取消 HF_DATASET 配置。禁止向工作机复制令牌。

## 5　填写控制机 local.sh

```bash
export DATA_DIR="$HOME/joint-seven-72"
export OUTPUT_DIR="$HOME/joint-results/joint72-01"
export REMOTE_BASE="joint-worker/joint72-01"
export CPU_JOBS=4
export JOINT_NODES=9
export STUDIES=benchmarks
# 如果 SSH 登录后默认环境无法调用正确的 python，则设置各机相同的激活脚本路径
# export REMOTE_ENV="/opt/venvs/joint/bin/activate"
# 如需强制走独立磁盘分发路径，可设置
# export FORCE_RSYNC=1
```

可选 STUDIES 为 all（完整矩阵）、benchmarks（示例默认，仅两组指数对照）、indices（开盘）、indices_close（收盘）、independent（三个市场独立）、focus（含本地 H1 对照）、cn、us_equities 或 us_etf。只做[历史指数对照](INDICES.md)可先设 benchmarks，后续改回 all 并复用同一输出根目录时，已完成的组会跳过。代码、输入和节点配置保持一致。

REMOTE_BASE 可以是相对远端主目录的路径或简单绝对路径，不能含空格、波浪号或 ..。输出目录和远端目录必须与其他实验隔离。local.sh、hosts.txt 已加入 .gitignore，远程分发也不会复制它们。所有节点的激活脚本须支持在非交互 bash 中运行。若使用 Conda，可在各机相同路径准备一个小脚本，先 source 对应的 conda.sh 再 conda activate，令 REMOTE_ENV 指向它。

## 6　先检查，再一键启动

```bash
cd "$HOME/chronograph-joint-scaling"
bash start.sh check
```

正常时会通过CPU 合成测试、分片核验、109 个文件的哈希检查、九台节点环境检查，并显示 Verified 72 H20s 和 shared 或 rsync。检查阶段不会训练真实行情。若 OUTPUT_DIR 已有 DONE，脚本视其为完成的运行，新实验请先换目录。

推荐在控制机使用 tmux。以下启动一次即可，不要在九台机器各执行一次。

```bash
tmux new -s joint72
cd "$HOME/chronograph-joint-scaling"
set -o pipefail
bash start.sh 2>&1 | tee -a "$HOME/joint72.log"
```

按 Ctrl+B，再按 D 退出前台，保留 tmux 会话。重新连接用 `tmux attach -t joint72`。建议提前确认 SSH 作业的运行时长和存储配额足够，且计算平台允许直接在节点使用这些 GPU。

## 7　看进度、恢复、验收

```bash
cd "$HOME/chronograph-joint-scaling"
bash start.sh status
tail -n 40 "$HOME/joint72.log"
```

共享盘模式直接读取记录。独立盘模式由控制机通过 SSH 查询各节点的已提交单元数。训练中可在某个节点执行 nvidia-smi。使用默认远端路径时，查看 rank 0 日志的示例如下。

```bash
ssh h20-01 'tail -n 4 joint-worker/joint72-01/indices/node-0/out/logs/node-0-*/train_0.log'
```

中断后先确认旧任务已停止，保持 hosts.txt 顺序、代码、软件版本、数据和输出路径不变，执行 `bash start.sh resume`。恢复会跳过已原子提交的完整年度单元，中途未完成的一次年度训练从头重跑。不要删除锁文件或伪造完成标记。独立盘模式会在全体训练完成后回收分片，H100 数据不要混入 H20 输出目录。

```bash
source local.sh
for study in indices indices_close; do
  dir="$OUTPUT_DIR/$study"
  test -f "$dir/DONE" && test -s "$dir/REPORT.md" && echo "$study 完成"
  ls "$dir"/{REPORT.md,summary.csv,contrasts.csv,yearly.csv,seeds.csv,geometry.csv}
done
```

每组选定的任务目录均需同时看到 DONE 和 REPORT.md。独立三个市场各 8,472 个年度单元，focus 是 5,520 个，indices 和 indices_close 各 1,680 个，合计 34,296 个。focus 和两组指数的主结果看 contrasts.csv 里 primary 为 True 的行，联合训练及适配要一起看 big_gain 与 interaction。独立市场各自的其他产物如下。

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
|输入校验失败|确认 DATA_DIR 包含八个子目录及 features.json，HF_REVISION 指向新数据提交，重新获取损坏文件，使用私有包内的 SHA-256 清单，公开仓库中的旧版同名文件仅供历史复现|
|rsync 失败或空间不足|检查路径权限和 df -h，在同一目录重试，保留远端已完成分片|
|某张卡显存不足|先检查共用 GPU 的其他进程与配额。若必须调微批，统一修改全部配置，并改用全新实验目录|
|训练计数已满 但没有 DONE|检查分片回传、CPU 回测和汇总日志。只有 DONE 和报告齐全才是完成|
