# ChronoGraph Joint Scaling

三个市场独立训练，随后在相同样本预算下比较横截面大小、联合训练、预训练后适配与模型容量的交互。采用年度滚动重训和跨年连续持仓。此仓库提供研究代码，输入数据需要单独授权。

[指数对照与退市处理](INDICES.md) · [九台 H20 启动教程](H20_SSH.md) · [多市场设计与统计](MARKETS.md) · [单市场矩阵](PROTOCOL.md) · [外推检查](SCALING.md) · [私有输入校验](fetch.py)

|任务目录|训练单元|研究内容|
|---|---:|---|
|cn|8,472|A 股每日流动性前 800，独立 177 配置|
|us_equities|8,472|固定美股名单中的每日前 500，独立 177 配置|
|us_etf|8,472|固定 ETF 名单中的每日前 80，独立 177 配置|
|focus|5,520|固定资产样本预算，缩池、扩池、联合、适配、滞后沪深300复核|
|indices|1,680|中证800、标普500历史名单，次日开盘，另评沪深300、中证500、道指30、中证1000、标普1000|
|indices_close|1,680|同一设计，次日收盘代理，独立训练和评价|

合计 34,296 个年度拟合，不含校准。前四组 CN 和 US 的数字表示流动性池宽度。不可将前四组结果标为中证800或标普500。美国两份回溯名单均存在样本选择风险。原来的单市场代码和数据可从各自首次提交复现，请不要用新代码接续旧任务。

## 在控制机执行

准备好 9 台各有 8 张 H20 的 Linux 主机、相同 Python 和 PyTorch 环境，以及具备读取权限的私有数据集。把实际配置写入忽略跟踪的 local.sh 和 hosts.txt。

```bash
cp hosts.example hosts.txt
cp config.example.sh local.sh
# 按 H20_SSH.md 配置主机、数据和输出路径
bash start.sh check
bash start.sh
```

只做历史指数对照可在 local.sh 设 `export STUDIES=benchmarks`。设置 STUDIES=all 时依次运行六组，每组使用整套 72 张卡。只研究容量交互时可在 local.sh 设 `export STUDIES=focus`，它自带独立 H1 基线，完整矩阵仍建议全部运行。查看进度和恢复分别用 `bash start.sh status` 和 `bash start.sh resume`。各子目录都有独立的 DONE 与 REPORT.md。

所有实验结论须等正式运行。现有 2023–2026 期间在早期研究中已使用，不能视为全新盲测。
