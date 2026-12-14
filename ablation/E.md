# 组员 E｜用算子删除实验指导管线修改

把本文交给本地 AI 执行。只负责 E 组，完成环境检查、正式搜索、测试、校验和 GitHub PR。每一步都检查退出码。不要重跑 A、B、C 或其他组，不要用测试分数调整方案。

## 1. 实验目标与成本

从 B 已选好的 54 个起点继续，每组追加两轮。每轮一次 DeepSeek Flash 请求，开启 Thinking High，最多 16384 个输出 token。一次生成一个局部修改和一个独立探索方案。全程 17 个数据集、54 个任务与种子组合、108 次计划请求、216 个候选位。网络错误最多尝试 3 次，丢失响应可能产生额外费用。使用本人有权限的 API 额度和 NVIDIA GPU。

E 组逐项删除当前管线的操作，在原有三个训练折上计算删除前后的损失。删除生成列时连同依赖该列的操作一起删除，并记录所有受影响的索引。正收益表示删除后表现更好。空管线没有可删操作，此时只用历史验证损失最低的非空方案做诊断，编辑起点仍为空。删除实验仅提供反馈，不直接纳入候选。算子越多，GPU 计算量越大。

两组共用 B 规则。每个新增候选相对固定的 B 起点和空管线都要降低三折平均损失，并分别至少赢两折。第一轮选出的方案用作第二轮编辑对象。最终在 B 起点和全部合格新增候选中选平均损失最低者，并列优先保留在先方案。全部 54 组冻结后才进行测试。保留 B 的组合直接复用 B 分数。

## 2. 从最新主仓库开始

先在 GitHub 网页 Fork [主仓库](https://github.com/songzipines/tfm-rsi-NLP-project) 到自己的账号。已有 Fork 可以直接使用。命令会从主仓库最新 main 克隆，推送到你的 Fork。请在 Windows PowerShell 中执行，路径尽量短。续跑时不要重复克隆。

```powershell
$account = Read-Host 'Your GitHub username'
git clone --depth 1 --branch main --origin upstream https://github.com/songzipines/tfm-rsi-NLP-project.git tfm-feedback-E
if ($LASTEXITCODE -ne 0) { throw 'Clone failed' }
Set-Location tfm-feedback-E
git remote add origin "https://github.com/$account/tfm-rsi-NLP-project.git"
git switch -c results/feedback-e
git remote -v
git rev-parse HEAD
```

记下起始提交哈希。若缺少 ablation/extend.py 或 results/selection-ablation/B/selection.json，先确认主仓库已发布最新交接提交。

## 3. 安装并检查

建议 Python 3.12 和支持 CUDA 12.8 的驱动。已有匹配环境可以把 $py 指向已有解释器。首次安装需联网。

```powershell
py -3.12 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
& $py -m pip install -r requirements-experiment.txt
& $py -m pip check
& $py -c "import torch; assert torch.cuda.is_available(); print(torch.__version__,torch.cuda.get_device_name(0))"
& $py ablation/run.py B verify
& $py ablation/extend.py E check-data
& $py ablation/selftest.py
```

以上不调用 API。确认输出包含 Verified B、All 54 training partitions and 162 folds match 和 Offline smoke tests passed。自检模拟两个算法分支，输出保存在临时目录，不计入正式实验。

## 4. 执行正式搜索

只在自己的终端输入密钥，不要发给 AI、写入文件或粘贴到聊天中。如果已设置 DEEPSEEK_API_KEY，直接使用。首次执行会自动下载并校验 TabICL 权重。如下载受限，可在 run 后追加 `--weights 'D:\tabicl-weights'`，目录内需要 tabicl-classifier-v2-20260212.ckpt 和 tabicl-regressor-v2-20260212.ckpt。

```powershell
$py = '.\.venv\Scripts\python.exe'
if (-not $env:DEEPSEEK_API_KEY) {
    $secret = Read-Host 'DeepSeek API key' -AsSecureString
    $env:DEEPSEEK_API_KEY = [System.Net.NetworkCredential]::new('', $secret).Password
    Remove-Variable secret
}
& $py -u ablation/extend.py E run
if ($LASTEXITCODE -ne 0) { throw 'Run interrupted. Resume in the same folder.' }
& $py ablation/extend.py E verify
if ($LASTEXITCODE -ne 0) { throw 'Verification failed' }
```

如本地 AI 无法处理隐藏输入，让组员本人在同一 PowerShell 窗口运行上面的代码。执行期间不要同时启动第二个进程。中断后在原仓库根目录、同一环境重复本节。已保存响应会复用，已有测试会跳过。不要删除 runs 下的断点，不要因为输出无效、重复或分数差而重跑。若出现哈希、配置或运行环境不匹配，保留现场并联系组长。

## 5. 验收与 PR

终端须显示 Verified E 54 seeds, 17 tasks。检查 results/feedback-extension/E/ 下的五个文件。

| 文件 | 核验内容 |
|---|---|
| trials.json | 54 组训练记录，每组两轮、每轮两个候选位，含反馈、状态与用量 |
| selection.json | 54 个最终选择、管线和三折损失 |
| evaluations.json | 所有更换管线的新增测试结果 |
| seeds.csv | 54 行逐种子成绩，B 和 value 分别是基准与本组成绩 |
| summary.csv | 17 行数据集均值，gain 为 B 损失减去本组损失，正值表示改善 |

只暂存本组文件，不使用 git add .。检查没有密钥、权重、原始 API 响应、运行缓存、其他组结果或配置修改。

```powershell
git add -- results/feedback-extension/E/trials.json results/feedback-extension/E/selection.json results/feedback-extension/E/evaluations.json results/feedback-extension/E/seeds.csv results/feedback-extension/E/summary.csv
git diff --cached --name-only
git diff --cached --check
```

确认只有以上五项且检查通过后执行。

```powershell
git commit -m "Add verified feedback extension E on 17 tasks"
git push -u origin results/feedback-e
git rev-parse HEAD
```

打开个人 Fork，点击 Compare & pull request。目标为 songzipines/tfm-rsi-NLP-project 的 main，来源为个人账号的 results/feedback-e。PR 标题用 Feedback extension E。正文写出起始提交、GPU、PyTorch 版本、更新组数和 verify 输出。提交后把 PR 链接与结果提交哈希发给组长。由组长负责合并。若需要 GitHub 登录，请本人在本机授权。
