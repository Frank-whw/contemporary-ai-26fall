# 实验三：CIFAR-10 图像分类

## 1. 运行环境

在仓库根目录执行 `uv sync --locked`。项目使用 Python 3.12，PyTorch 和 torchvision 的版本由根目录 `uv.lock` 固定。程序按 MPS、CUDA、CPU 的顺序选择设备。

首次训练由 torchvision 下载 CIFAR-10 和 ResNet18 ImageNet 权重到 `data/`。下载数据时如果遇到网络错误，可从数据集官网取得 Python 版压缩包，保存到 `data/cifar-10-python.tar.gz`，由 torchvision 校验解包。[CIFAR-10 官网](https://www.cs.toronto.edu/~kriz/cifar.html)

## 2. 文件组织

| 文件 | 用途 |
| --- | --- |
| `run.py` | 训练、正式评估、出图的统一入口 |
| `src/data.py`、`src/models.py` | 分层划分、两套输入预处理和模型定义 |
| `src/train.py`、`src/eval.py`、`src/plot.py` | 最佳权重选择、评估产物和插图 |
| `tests/test_shapes.py` | 用假数据检查划分、预处理、形状和微调冻结 |
| `report/report.md` | 实验结果和分析 |

## 3. 运行顺序

在 `Lab3/` 目录执行。

```bash
uv run python tests/test_shapes.py
uv run python run.py --quick
uv run python run.py --all
uv run python run.py supplement
uv run python run.py robust
uv run python run.py --plot
```

`supplement` 是事后补充实验，在三个主配置测完之后才定下来。三组 ResNet18 都直接吃 32×32 输入：`conv1` stride 改为 1，并去掉 maxpool。`resnet32_pretrained` 从 ImageNet 权重出发，`resnet32_scratch` 随机初始化，两组都用 SGD、学习率 0.1、40 轮余弦退火，卷积核和全连接权重都加 `5e-4` 衰减。`resnet32_pretrained_lr0.01` 只把预训练组的学习率改为 0.01，依据是 `resnet32_pretrained` 的验证曲线从第一轮起就落后于随机初始化。每组仍取验证准确率最高的 checkpoint，在官方测试集上各评一次，结果单独记在 `summary.json` 的 `supplementary` 下，不替换主结果。Apple M5 的 MPS 上每组约 60–70 分钟。

`robust` 用已有 checkpoint 在官方测试集上加四种扰动各评一次，不训练：亮度乘 0.75、亮度乘 0.5、中心 8×8 置零、中心 12×12 置零。扰动在缩放和归一化之前、在 0–255 像素上施加。`outputs/robustness.csv` 里已有的配置会被复用，只评估新增的 checkpoint。

`--quick` 覆盖全部阶段，每组只训练一轮，训练、验证和评估各跑最多两个 batch。评估采用官方训练集划出的另一段验证样本，结果保存在 `outputs/quick/`。全量实验依次运行 `train`、`test` 和 `plot`，也可分阶段执行。默认使用两个 DataLoader worker，调试时可用 `--workers 0`。

每个配置训练完成后登记最佳轮和末轮。中断后重跑相同命令可复用已完成配置，未完成的配置从头训练。正式预测一旦落盘，后续评估复用预测 CSV。需要从零复现时，先归档原来的 `outputs/` 和 `report/figures/`，再运行 `--all`。

## 4. 结果位置

| 路径 | 内容 |
| --- | --- |
| `outputs/split_indices.npz` | 三个配置共用的 45,000／5,000 分层索引 |
| `outputs/history_*.csv`、`outputs/checkpoints/*.pt` | 逐轮训练和验证指标、各组最佳权重 |
| `outputs/test_preds_*.csv` | 官方测试集原始索引、真实类别、预测类别和置信度 |
| `outputs/confusion_*.csv`、`outputs/wrong_examples_*.png` | 混淆计数和带标注的错例拼图 |
| `outputs/robustness.csv` | 各配置在原图和四种扰动下的测试准确率 |
| `outputs/summary.json`、`report/figures/` | 实验配置、指标汇总和报告插图 |

## 5. 复现性

Python、NumPy、PyTorch、DataLoader 和分层划分都使用种子 42。MPS 训练的浮点结果可能随环境变化，复现时以划分索引、配置和选择规则为准。最佳权重按最高验证准确率选取，并列取较早轮。三组训练完成后才评估官方测试集，每个配置的正式结果都写入报告。
