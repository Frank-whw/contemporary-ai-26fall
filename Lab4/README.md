# 实验四：Seq2Seq 模型的设计与实现

当代人工智能 · 王宏伟（10245501488）

在 Multi30k 德译英（de→en）上，比较参数量对齐（总参数约 7.58M，误差 ±0.2%）的四个模型：

| 代号 | 结构 |
|---|---|
| M1 `rnn_vanilla` | 2 层 BiLSTM 编码器 + 桥接层 + 2 层 LSTM 解码器，无注意力 |
| M2 `rnn_attn` | M1 的骨干 + 加性（Bahdanau）注意力 |
| M3 `trans_postln` | 手写 Transformer：正弦位置编码、Post-LN、ReLU FFN |
| M4 `trans_modern` | 手写 Transformer：Pre-LN、RoPE、RMSNorm、SwiGLU |

四个模型的源端嵌入、目标端嵌入和输出投影共享同一个 8000×256 矩阵。注意力、各种掩码、位置编码和 FFN 全部手写，没有使用 `nn.Transformer`、`nn.MultiheadAttention` 或 `F.scaled_dot_product_attention`。

## 环境

```bash
pip install -r requirements.txt      # Python 3.12；正式实验使用 torch 2.14.1+cu130、NVIDIA H200、FP32
```

## 数据与评估模型

程序只读取本地快照，不在训练中联网，所以无法联网的 GPU 节点也能运行。在任意一台能联网的机器上执行一次：

```bash
export HF_ENDPOINT=https://hf-mirror.com   # 可选，国内网络使用
bash code/scripts/download.sh             # -> data/multi30k/*.jsonl 和 hf_home/（microsoft/deberta-large-mnli）
```

数据集使用 `bentrevett/multi30k` 官方划分：训练集 29,000 对、验证集 1,014 对、测试集 1,000 对，划分不做任何改动。共享 BPE 词表（大小 8000）只在训练集的德语和英语句子上拟合，结果缓存在 `data/bpe8000.json`。

## 一键复现

```bash
bash code/scripts/run_h200.sh    # 未设置时 HF_HOME 默认为 <仓库根>/hf_home
```

脚本依次完成以下步骤，所有 run 在同一张 GPU 上串行执行：

1. 单元测试。
2. 四个模型各跑 3 个种子（42/43/44）。
3. seed 42 的消融实验：warmup 与学习率、label smoothing、scheduled sampling，以及去掉梯度裁剪的 6+6 层压力测试。
4. 吞吐随序列长度变化的微基准。
5. 测试集评估：BLEU-1/2/4、ROUGE-L、BERTScore，以及 beam × 长度惩罚网格。
6. 汇总结果。

结果写入 `outputs/`。重新运行会跳过已完成的 run 和评估。在 H200 上全部跑完约 2 小时。

分步运行（在 `code/` 下执行）：

```bash
python tests/test_all.py                                  # 参数量对齐、权重共享、因果掩码、beam=1 与 greedy 一致、BPE 只在训练集拟合
python train.py --model trans_modern --seed 42 [--quick]  # --quick：512 对训练样本、2 个 epoch，用于冒烟测试
python evaluate.py --runs trans_modern_s42 --grid --attn [--quick]  # 测试集评估；--quick 只评前 64 句
python evaluate.py --summarize [--quick]                 # 生成 outputs/summary.json 和 main_results.csv
python visualize.py [--quick]                            # 生成 report/figures/*.pdf 和 outputs/cases.json
```

## 代码结构

| 文件 | 内容 |
|---|---|
| `data.py` | 读取本地快照、校验划分大小、只在训练集上拟合共享 BPE、按长度分桶组 batch |
| `models/rnn.py` | M1、M2：packed BiLSTM、桥接层、加性注意力、scheduled sampling |
| `models/transformer.py` | M3、M4：手写多头注意力（可导出注意力权重）、RoPE、RMSNorm、SwiGLU、Post-LN 和 Pre-LN |
| `decode.py` | 批量 greedy 解码、带 GNMT 长度惩罚的批量 beam search |
| `metrics.py` | sacrebleu 语料级 BLEU（13a 分词，均匀权重）、ROUGE-L F1、按官方配置调用的 BERTScore |
| `train.py` | AdamW、warmup + inverse-sqrt 学习率调度；记录逐 epoch 曲线、`cuda.synchronize` 计时、吞吐、显存峰值、逐层梯度范数 |
| `evaluate.py` | 测试集指标、解码网格、句长分桶、注意力导出、结果汇总 |
| `bench_length.py` | 用合成数据测吞吐随序列长度的变化 |
| `visualize.py` | 只读取 `outputs/`，生成 5 张矢量图和案例候选 |

## 说明

- BERTScore 按作业规定的调用方式运行：`score(cands, refs, model_type="microsoft/deberta-large-mnli", lang="en", verbose=True)`，取 `F1.mean()`。在 transformers 5 下，`bert_score` 0.3.13 有两处兼容问题，`metrics._patch_bert_score` 做了处理，两处都不改变分数：
  - 分词器没有 `model_max_length`，导致溢出，补丁将其设为 DeBERTa 的 512；
  - 空候选句的编码方式在 transformers 5 中已被移除，补丁改用等价的 `[CLS, SEP]` 编码。
- 正式实验关闭了 TF32，使用纯 FP32。单 epoch 用时和吞吐取第 2 个 epoch 起的中位数，第 1 个 epoch 包含 CUDA kernel 首次加载的开销。
- 训练轮数：Transformer 50 个 epoch，RNN 100 个 epoch（RNN 在 50 个 epoch 时验证集 BLEU 仍在上升）。checkpoint 均按验证集 BLEU-4 选取，测试集只在最后评估一次。
