# V1 低光照目标检测 — 数据审计与 YOLO11n 基线

2026 年实验室技术考核 V1 项目仓库。

## 项目简介

- **赛题**：3LC Low-Light Detection Challenge（ExDark 低光照目标检测，12 类）。
- **官方契约**：在 3LC Hub 的 Kaggle Competition 插件中，以 **COCO 预训练 `yolo11n.pt`**（官方固定权重）在 **640 px** 下训练、预测并提交；官方强调该比赛比的是数据工作（找错标、漏标并修正）。
- **本项目工作**：
  1. 从官方 CDN 下载并校验 starter kit v3（5910 训练 / 733 验证 / 715 测试图像，10 个压缩包共 623,653,032 字节）；
  2. 对训练/验证标注做全量程序化审计（缺失、越界、重复框、极小框、超大框、贴边框、类别分布等）；
  3. 在本地用固定权重 `yolo11n.pt`（sha256 `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1`）以 640 px 训练 YOLO11n 基线，并在验证集上评估；
  4. 对 715 张测试图做推理，按官方 `sample_submission.csv` 格式生成 `results/submission.csv`（`class conf xc yc w h`，坐标归一化）。

> 说明：本题官方要求最终通过 3LC Hub 插件在 Kaggle 提交。本仓库的本地训练/推理脚本用于复现实验与生成候选提交文件。本次未配置 3LC 账号/API key，因此**尚未在 3LC Hub 中生成官方插件 Run，也未向 Kaggle 提交**；若需正式成绩，应在 3LC Hub 中导入同一 starter kit 并复现同等配置。

## 环境要求

- Windows 10/11，NVIDIA 显卡（实测 RTX 5060 Laptop 8 GB，驱动 592.15，支持 CUDA 12.8 / SM 12.0）。
- Python 3.12（本项目安装于 `D:\develop\python312`，独立虚拟环境 `D:\develop\v1-venv`）。
- 关键依赖：
  - `torch==2.9.1+cu128`
  - `torchvision==0.24.1+cu128`
  - `ultralytics==8.4.66`

本项目下载的开发软件统一放在 `D:\develop` 下（与已有的 `python`、`VScode`、`PyCharm` 等并列）：

| 路径 | 用途 |
|---|---|
| `D:\develop\python312` | Python 3.12 运行时 |
| `D:\develop\uv` | uv 包管理器 |
| `D:\develop\v1-venv` | 项目虚拟环境 |
| `D:\develop\v1-wheels` | 离线依赖 wheel 与 `yolo11n.pt` |
| `D:\develop\uv-cache` | uv 缓存 |
| `D:\develop\v1-config` | Ultralytics 配置（`YOLO_CONFIG_DIR`） |

首次搭建环境：

```powershell
# Python 3.12 与 uv 已分别安装到 D:\develop\python312、D:\develop\uv
$env:UV_CACHE_DIR = 'D:\develop\uv-cache'
D:\develop\uv\uv.exe venv D:\develop\v1-venv --python D:\develop\python312\python.exe
D:\develop\uv\uv.exe pip install --python D:\develop\v1-venv\Scripts\python.exe `
  D:\develop\v1-wheels\torch-2.9.1+cu128-cp312-cp312-win_amd64.whl `
  D:\develop\v1-wheels\torchvision-0.24.1+cu128-cp312-cp312-win_amd64.whl `
  ultralytics==8.4.66
```

数据获取：官方 starter kit 清单地址为 `https://competitions.3lc.ai/kaggle/exdark-low-light/starter-kit/v3/manifest.json`，按清单下载 `part-00` ~ `part-09` 共 10 个 zip 并校验 sha256，解压得到 `starter_kit/`（含 `dataset.yaml`、`sample_submission.csv`、`images/`、`labels/`、`LICENSE-ExDark.txt`）。本机数据放在 `D:\实验室\v1_data\kit\starter_kit`，并通过目录联接 `D:\v1_work\data\starter_kit` 提供 ASCII 路径访问。

## 运行方法

以下命令在 Windows PowerShell 中于仓库根目录运行，使用 `D:\develop\v1-venv` 中的 Python：

```powershell
$py = 'D:\develop\v1-venv\Scripts\python.exe'
$env:YOLO_CONFIG_DIR = 'D:\develop\v1-config'

# 0. 数据集配置（示例见 configs/dataset.yaml，按本机数据路径修改）
#    12 类顺序必须与官方一致，不可修改

# 1. 数据审计
& $py scripts\audit_dataset.py `
  --data-dir D:\v1_work\data\starter_kit `
  --out results\audit_report.json

# 2. 训练基线（YOLO11n，640px，10 epochs；本次实测约 9.5 分钟）
& $py scripts\train.py `
  --data D:\v1_work\data\dataset_local.yaml `
  --weights D:\develop\v1-wheels\yolo11n.pt `
  --project D:\v1_work\runs --name baseline_e10 `
  --epochs 10 --imgsz 640 --batch 16 --device 0 --workers 4

# 3. 测试集推理并生成提交 CSV（使用仓库内 weights/best.pt）
& $py scripts\predict.py `
  --weights weights\best.pt `
  --data-dir D:\v1_work\data\starter_kit `
  --out results\submission.csv --conf 0.01 --iou 0.7 --imgsz 640
```

## 模型辅助复核与评测诊断

本分支新增的模型辅助候选挖掘脚本只生成 CSV 和预览，**不修改任何标签**。未匹配预测可能是误检或漏标；模型漏检 GT 也不能证明标签错误。只允许对人工确认的问题创建独立、版本化的 train 修订；val 仅作只读评估，test 不用于调参。详细边界见 `docs/DATA_REVIEW_PROTOCOL.md`。

```powershell
# 先从 train 开始；候选必须人工复核
& $py scripts\mine_review_candidates.py --data-dir D:\v1_work\data\starter_kit `
  --weights weights\best.pt --split train --out-dir results\review_candidates_train --device 0

# val 仅作只读诊断
& $py scripts\mine_review_candidates.py --data-dir D:\v1_work\data\starter_kit `
  --weights weights\best.pt --split val --out-dir results\review_candidates_val --device 0

# 置信度阈值下的 Precision / Recall / F1 operating point（不是 AP50）
& $py scripts\threshold_sweep.py --data-dir D:\v1_work\data\starter_kit `
  --weights weights\best.pt --split val --out results\threshold_sweep.csv --device 0

# epoch 9 / epoch 10 配对 Bootstrap；请核对本机 epoch 10 权重路径
& $py scripts\bootstrap_compare.py --data-dir D:\v1_work\data\starter_kit `
  --weights-a weights\best.pt --weights-b D:\v1_work\runs\baseline_e10\weights\last.pt `
  --out results\bootstrap_epoch9_vs10.json --bootstrap 1000 --seed 0 --device 0
```

Bootstrap 输出是本地 COCO-style AP50 诊断，不是 3LC 官方 evaluator 或 Hub Run。不得把它表述为官方成绩。

## 新增文件

- `scripts/v1_eval_utils.py`：标签加载、推理、IoU、一对一匹配及本地 AP50 诊断。
- `scripts/mine_review_candidates.py`：模型与标签差异候选挖掘；不修改标签。
- `scripts/threshold_sweep.py`：阈值 operating-point 分析；不计算 AP50。
- `scripts/bootstrap_compare.py`：配对图像 Bootstrap 诊断。
- `tests/test_v1_eval_utils.py`：评测函数单元测试。
- `docs/DATA_REVIEW_PROTOCOL.md`：数据复核与修订协议。
- `assets/README.md`：三张真实 AI 对话截图的文件命名要求。

## 运行演示

![运行演示](demo.gif)

> 说明：该 GIF 是根据本项目实际运行输出（`results/audit_report.json`、`results/train_results.csv`、`results/val_metrics.json` 与 `predict.py` 的终端输出）自动渲染生成的演示动画，不是录屏；其中展示了数据审计、训练日志、测试推理生成 715 行提交 CSV 与验证集指标的实际数值。

## 数据审计结果

完整机器可读结果见 `results/audit_report.json`。核心结论：

| 项目 | 训练集 | 验证集 |
|---|---|---|
| 图像数 | 5910 | 733 |
| 标注文件数 | 5910 | 733 |
| 标注框总数 | 18959 | 2725 |
| 无标注框图像 | 0 | 0 |
| 非法标注行 | 0 | 0 |
| 平均框数/图 | 3.208 | 3.718 |
| 单图最多框数 | 58 | 42 |
| 框数 > 20 的图像 | 30 | 7 |
| 极小框（w 或 h < 0.01） | 0 | 2 |
| 超大框（面积 > 0.5） | 733 | 103 |
| 贴边框 | 147 | 114 |
| 同类高度重叠框对（IoU ≥ 0.85） | 0 | 0 |

类别分布（训练 / 验证）：

- People 5966 / 866，Car 2338 / 352，Chair 1900 / 299，Cup 1323 / 205，Bottle 1277 / 174，Table 1187 / 162，Boat 1111 / 156，Bicycle 894 / 127，Motorbike 857 / 114，Dog 814 / 102，Cat 727 / 91，Bus 565 / 77。

数据质量判断：

- **结构完整性良好**：图像与标注一一对应，无缺失标注、无非法行、无越界坐标；Ultralytics 缓存扫描显示 train 5910 与 val 733 均为 0 corrupt / 0 backgrounds。
- **类别不平衡明显**：People 与 Car 数量远多于 Bus/Cat；这对稀有类别 AP 影响最大。
- **可供人工复核的候选**：30 张训练图框数 > 20（场景拥挤）、733 个训练超大框、147 个训练贴边框；验证集有 2 个极小框（`2015_00910` 的 class 10 约 0.0085×0.0229、`2015_01103` 的 class 1 约 0.0195×0.0095，均在 `<0.01` 阈值附近）。程序化硬规则未发现重复框与越界框。
- **测试集**：715 张测试图（全部 `.jpg`）与 `sample_submission.csv` 的 715 个 `image_id` 集合和顺序完全一致；测试标签不公开。

## 数据质量优化说明

- 本轮已实现可复现的全量结构审计脚本 `scripts/audit_dataset.py`，检查项包括：图像-标注一一对应、字段数、类别 id、坐标范围（YOLO normalized）、极小框、超大框、贴边框、同类重叠框对、类别平衡、测试集 image_id 顺序一致性。
- 审计结论是**未发现可确定的硬性错标**，因此没有对官方标注做未经证实的修改，避免引入新的噪声；训练/验证全部使用官方 starter kit v3 原始划分。
- 后续可执行的优化路线（在 3LC Hub 中）：以模型高置信预测与现有标注的 IoU 不一致为线索，筛选可能的漏标/类别错标/框偏移样本，人工或双模型复核后在 3LC 中创建数据表修订并重新训练，对比验证集 mAP50 与每类 AP50。

## 训练与验证结果

- 训练配置：YOLO11n，`imgsz=640`，`batch=16`，`epochs=10`，`seed=0`，`workers=4`，AMP 开启，使用官方固定 COCO 预训练权重初始化（检测头按 12 类重建；迁移 448/499 项权重，冻结 dfl 最后一层卷积）。
- 硬件与耗时：RTX 5060 Laptop 8 GB，CUDA 12.8（`torch 2.9.1+cu128`）。
- 训练耗时：10 个 epoch 共约 567 秒（约 9.5 分钟，含每轮验证）。
- 验证指标（`weights/best.pt`，即 10 轮训练中验证 fitness 最高的 epoch 9 权重，在 733 张验证图上重新评估）：
  - **mAP50 = 0.5849**
  - **mAP50-95 = 0.3558**
  - Precision = 0.6473，Recall = 0.5277
  - 同一次 10 轮训练的最后一轮（epoch 10）结果为 mAP50 = 0.5868、mAP50-95 = 0.3525。Ultralytics 默认 fitness 并非只看 mAP50，因此 `best.pt`（epoch 9）与单看 mAP50 最高的 epoch 不一定相同。
  - epoch 10 的 mAP50 点估计比 epoch 9 高约 0.0026，但尚无配对 Bootstrap 结果，不能据此断言泛化能力提升。
- 推理速度（验证集，batch=16，RTX 5060 Laptop 8GB）：预处理约 0.84 ms/张、推理约 2.11 ms/张、后处理约 0.92 ms/张（Ultralytics 计时口径）。

每类验证 AP50 / AP50-95：

| 类别 | AP50 | AP50-95 |
|---|---:|---:|
| Bicycle | 0.5823 | 0.3666 |
| Boat | 0.6003 | 0.3010 |
| Bottle | 0.5863 | 0.3438 |
| Bus | 0.7547 | 0.5752 |
| Car | 0.6394 | 0.3876 |
| Cat | 0.6257 | 0.3610 |
| Chair | 0.4728 | 0.2629 |
| Cup | 0.5537 | 0.3484 |
| Dog | 0.6125 | 0.3929 |
| Motorbike | 0.5528 | 0.3716 |
| People | 0.5982 | 0.3196 |
| Table | 0.4397 | 0.2389 |

训练曲线、混淆矩阵等图表见 `results/`（`BoxF1_curve.png`、`BoxPR_curve.png`、`confusion_matrix.png`、`confusion_matrix_normalized.png`、`train_results.csv`、`val_metrics.json`）。最弱类别是 Table（AP50 0.4397）和 Chair（0.4728），可作为数据复核优先对象。

测试提交：`results/submission.csv`，715 行数据 + 表头，列为 `id,image_id,prediction_string`；每个框为空格分隔的 `class conf xc yc w h`，坐标归一化到 `[0,1]`，无检测框时写 `no box`。提交校验结果：715 行 `id` 与 `image_id` 均与 `sample_submission.csv` 完全同序；无格式错误行；坐标全部在 `[0,1]` 内；共 21480 个预测框（每图最多 100 个），0 张 `no box` 图像，置信度范围 0.01–0.984；推理耗时约 12 秒。注：`conf=0.01` 为本次候选提交使用的低阈值，阈值属于推理超参，正式提交时应按 3LC 插件允许的契约设置。

## 仓库文件说明

- `scripts/audit_dataset.py`：数据审计（输出 `results/audit_report.json`）。
- `scripts/train.py`：本地 YOLO11n 训练脚本（官方契约：640 px、固定 COCO 权重）。
- `scripts/predict.py`：测试集推理并按官方格式写 CSV。
- `configs/dataset.yaml`：数据集配置示例。
- `weights/best.pt`：10 epochs 基线的验证最优权重。
- `results/`：审计报告、验证指标、训练曲线/混淆矩阵、`submission.csv`。
- `LICENSE-ExDark.txt`：ExDark 数据集许可（保持原样）。
- `demo.gif`：由实际运行输出渲染的运行演示 GIF。

## 许可与致谢

- 数据来自 ExDark（BSD 3-Clause），竞赛数据仅限本竞赛使用；详见仓库内 `LICENSE-ExDark.txt`。
- 引用：Loh, Y. P., & Chan, C. S. (2019). Getting to know low-light images with the Exclusively Dark dataset. *CVIU*, 178, 30–42.
- 竞赛组织者的标注修订与数据划分贡献采用 CC BY 4.0（3LC）。

## AI 辅助过程

> 以下 3 张图片必须是本人真实 AI 交流截图；目前尚未包含，请分别保存为 `assets/ai-chat-1.png`、`assets/ai-chat-2.png`、`assets/ai-chat-3.png` 后再提交，不得合成或伪造。

![AI 辅助 1](assets/ai-chat-1.png)

![AI 辅助 2](assets/ai-chat-2.png)

![AI 辅助 3](assets/ai-chat-3.png)
