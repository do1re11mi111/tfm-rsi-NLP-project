# 组员 B｜三折多数获胜

请让本地 AI 按本文完成实验、核验、提交和 PR。本文中的命令在 Windows PowerShell 中运行。每一步检查退出码，遇到非零退出码先解决问题。不要因分数不理想更改规则或重选候选。

## 实验范围

只跑策略 B。原策略 A 已完成。本实验固定此前两轮 Thinking 生成的 216 个候选，覆盖 17 个数据集、54 个任务与种子组合。另 4 个数据集采用不同的续跑流程，不参与本次比较。不要调用 DeepSeek，不需要 API Key，不生成新候选，不改动配置、种子或数据集。

每组有一个原始起点和四个新增候选。三折验证损失分别为二分类的 1 − ROC-AUC、多分类的 Log Loss、回归的 RMSE。损失越低越好。

每个新候选都和固定起点、空管线分别比较。对两个参照都必须满足三折平均损失严格降低，且至少两折严格获胜。取消折间标准差惩罚和 Bootstrap 门槛。合格者中选平均损失最低的方案，无合格者则保留起点。

并列时按起点、r7p1、r7p2、r8p1、r8p2 的顺序优先。脚本先用 candidates.json 冻结全部选择，随后才读取 reference_A.json。与 A 相同的管线沿用 A 的成绩。其余管线用相同的 TabICLv2 权重、官方划分和 CUDA 评测。不要用测试成绩选方案。

## 1. 获取代码

在 GitHub 上将 [主仓库](https://github.com/songzipines/tfm-rsi-NLP-project) Fork 到自己的账号。已有 Fork 的同学可以直接使用。以下命令从主仓库最新 main 新建本地目录，推送目标为个人 Fork，避免旧 Fork 缺少文件。已有本次实验目录且需要续跑时跳到第 3 步。

```powershell
$account = Read-Host 'Your GitHub username'
git clone --depth 1 --branch main --origin upstream https://github.com/songzipines/tfm-rsi-NLP-project.git tfm-selection-B
Set-Location tfm-selection-B
git remote add origin "https://github.com/$account/tfm-rsi-NLP-project.git"
git switch -c results/selection-b
git remote -v
git rev-parse HEAD
```

如果缺少 ablation/run.py，确认主仓库的交接提交已发布。不要用先前的搜索脚本替代。

## 2. 安装依赖并检查环境

使用 Python 3.12、NVIDIA 显卡和兼容 CUDA 12.8 的驱动。在仓库根目录执行。已有相同环境时可直接使用其中的 Python。

```powershell
py -3.12 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
& $py -m pip install -r requirements-experiment.txt
& $py -m pip check
& $py -c "import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))"
& $py ablation/run.py B plan
& $py ablation/run.py B check-data
```

预期输出为 28 updates、18 GPU tests、36 reused A scores 和 Data and transformations OK。更新次数相对初始方案统计，GPU 次数相对 A 最终选择统计。

## 3. 运行并核验

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -u ablation/run.py B run
if ($LASTEXITCODE -ne 0) { throw 'Run failed' }
& $py ablation/run.py B verify
if ($LASTEXITCODE -ne 0) { throw 'Verification failed' }
```

首次运行自动从 Hugging Face 下载并校验两个模型权重。若下载受限，请向组长索取下列原始文件，放到仓库外的目录，再给 run 命令加参数 `--weights 'D:\tabicl-weights'`。不得改用其他检查点或切换 CPU。

- `tabicl-classifier-v2-20260212.ckpt`
- `tabicl-regressor-v2-20260212.ckpt`

中断后在同一目录重复第 3 步。每完成一次评测脚本都会保存进度。校验通过后应显示 `Verified B 54 seeds, 17 tasks`。只提交 results/selection-ablation/B/ 下的四个文件。

| 文件 | 验收内容 |
|---|---|
| selection.json | 54 组冻结选择和输入摘要 |
| evaluations.json | 18 次新增 GPU 测试，含设备、划分和指标 |
| seeds.csv | 54 行逐种子结果，含 36 行 reuse_A |
| summary.csv | 17 行数据集均值，gain 为 A 损失减去 B 损失，正值代表改善 |

## 4. 提交到个人 Fork，向主仓库发 PR

确认本次提交只含以下四个文件。不要提交权重、虚拟环境、令牌、日志、其他组的结果或本地配置。若 GitHub 需要登录，请由账号本人在本机完成授权。

```powershell
git add -- results/selection-ablation/B/selection.json results/selection-ablation/B/evaluations.json results/selection-ablation/B/seeds.csv results/selection-ablation/B/summary.csv
git diff --cached --name-only
git diff --cached --check
```

确认清单无误再执行。

```powershell
git commit -m "Add verified policy B selection results for 17 tasks"
git push -u origin results/selection-b
git rev-parse HEAD
```

在 GitHub 打开自己的 Fork，点 Compare & pull request。目标选择 songzipines/tfm-rsi-NLP-project 的 main，来源选择个人 Fork 的 results/selection-b。PR 标题使用 `Policy B selection ablation`。正文列出显卡、PyTorch 版本、18 条新增评测、36 条复用记录和 verify 输出。创建后将 PR 链接和提交哈希交给组长，等待组长合并。没有推送或创建 PR 权限时，请明确告知已完成的步骤和待操作项。
