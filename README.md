[http://127.0.0.1:8765/](https://nmt-training-platform.app.workbuddy.host/?sharecode=3CUGAMGJ22)

# NLP-5：基于 Transformer 的中英文神经机器翻译

从零实现 Transformer 编码器-解码器，完成 **中译英（zh→en）** 与 **英译中（en→zh）** 双向神经机器翻译，并使用 BLEU-4 评价。

## 1. 项目结构

```
.
├── data/
│   ├── raw/                    # OPUS-100 en-zh 原始 parquet 与清洗后 jsonl
│   ├── tokenizer/              # 训练好的中/英 SentencePiece BPE 模型
│   └── processed/{zh2en,en2zh}/# 分词缓存
├── src/
│   ├── model.py                # 位置编码、缩放点积注意力、多头注意力、编码器/解码器
│   ├── tokenizer.py            # SentencePiece BPE 封装
│   ├── data.py                 # 语料清洗、数据集与 collate、BLEU 分词
│   ├── prepare_data.py         # 数据清洗 + BPE 训练 + 分词缓存
│   ├── decode.py               # 贪心搜索与束搜索
│   ├── bleu.py                 # 语料级 BLEU-4（含 brevity penalty）
│   ├── train.py                # 训练循环（AMP、warmup+cosine、标签平滑、早停保存）
│   ├── translate.py            # 单句/批量翻译与注意力热力图
│   └── evaluate.py             # 测试集 BLEU 评估与样例输出
├── outputs/{zh2en,en2zh}/      # 模型权重、训练曲线日志、评估结果、注意力图
├── report/                     # 项目报告
└── requirements.txt
```

## 2. 环境与硬件

- Python 3.10+，PyTorch 2.6+（支持 CUDA 12.x）
- 显存需求：实测峰值 **1.53 GB**（小型 Transformer：`d_model=128, n_heads=4, n_layers=2, d_ff=512`，约 3M 参数），满足 8GB+ 显存要求
- 本地验证设备：NVIDIA GeForce RTX 4060 Laptop GPU（8 GB）

安装依赖（Windows 上使用 CUDA 12.x 时，先装 CPU 版依赖再替换为 GPU 版 PyTorch）：

```bash
pip install -r requirements.txt
# Windows + CUDA 12.8：
pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.11.0+cu128
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

仓库通过 `.github/workflows/ci.yml` 在每次 push / PR 时自动校验 Python 3.10 依赖、Transformer 前向/反向、贪心与束搜索解码以及分词器加载。大体积语料（`data/raw/`、`data/processed/`）和模型权重（`*.pt`）不纳入 Git，需按第 3、4 节重新生成；已训练好的评估结果、训练曲线和注意力图保存在 `outputs/` 中。

### 云端 GPU 复现（任选其一）

| 平台              | 推荐配置                  | 说明                |
| --------------- | --------------------- | ----------------- |
| Google Colab    | T4 / L4（16GB）         | 免费额度即可；设置 GPU 运行时 |
| AutoDL / 恒源云    | RTX 3090 / 4090（24GB） | 按小时计费，国内下载快       |
| Kaggle Notebook | T4 × 2（30GB）          | 每周免费时长            |

Colab 示例：

```bash
!pip install -q -r requirements.txt
!git clone <你的仓库地址> && cd <仓库目录>
!python src/prepare_data.py --data-dir data --max-train 120000 --vocab-size 8000
!python src/train.py --direction zh2en --data-dir data --out-dir outputs/zh2en --epochs 10
!python src/train.py --direction en2zh --data-dir data --out-dir outputs/en2zh --epochs 10
```

## 3. 数据

使用 **OPUS-100 (`Helsinki-NLP/opus-100`, `en-zh`)** 平行语料（PARQUET 格式，约 100 万句对），经清洗后默认取 12 万句对用于训练，官方验证集/测试集各约 1000 句对。

清洗规则：去控制字符、过滤长度异常与中英比例失衡句对；中/英分别训练 `vocab_size=8000` 的 SentencePiece BPE 词表，开启 `byte_fallback` 防止 OOV。

若需从零下载数据（国内可用 `hf-mirror`）：

```bash
export HF_ENDPOINT=https://hf-mirror.com
# 下载 en-zh/train-00000-of-00001.parquet、validation-*.parquet、test-*.parquet 到 data/raw/
# 分别重命名为 train.parquet、val.parquet、test.parquet
python src/prepare_data.py
```

## 4. 快速开始

```bash
# 1) 数据准备（一次即可，两个方向共享）
python src/prepare_data.py --max-train 120000 --vocab-size 8000

# 2) 训练中译英
python src/train.py --direction zh2en --epochs 14 --batch-size 128 --lr 8e-4 --warmup-steps 800

# 3) 训练英译中
python src/train.py --direction en2zh --epochs 14 --batch-size 128 --lr 8e-4 --warmup-steps 800

# 4) 测试集 BLEU 评估
python src/evaluate.py --direction zh2en
python src/evaluate.py --direction en2zh

# 5) 单句翻译与注意力可视化
python src/translate.py --direction zh2en --text "我喜欢学习机器学习。" --visualize
```

## 4.5 全栈训练平台（Web UI）

基于上述同一套 Transformer 模型搭建本地全栈训练平台，使用 Python 标准库 HTTP 服务 + 原生前端，无需额外安装 Web 依赖：

```bash
# Windows 可直接双击 platform/start.bat
python platform/server.py --host 127.0.0.1 --port 8765
# 浏览器打开 http://127.0.0.1:8765
```

平台功能菜单：

| 菜单 | 功能 |
| --- | --- |
| 算力概览 | 检测本地 GPU/CPU、跑矩阵乘法基准（GFLOPS），自动推荐并回退训练设备 |
| 菜单一 · 数据管理 | 数据加载与统计、句对表格分页显示、按比例与种子划分 train/val/test、平行语料增强（源端词丢弃、相邻词交换、大小写/标点扰动、双向互换）与预览导出 |
| 菜单二 · 模型加载 | 选择已有 `best.pt`/`last.pt` 或平台训练权重，可视化 Encoder-Decoder 架构、模块参数明细与配置，前向形状冒烟验证 |
| 菜单三 · 模型训练 | 配置轮数、批次、学习率、优化器（AdamW/Adam/SGD）、warmup、标签平滑、AMP、设备与断点续训；两个图形区实时对比训练/验证损失与 Token 准确率/BLEU-4 |
| 菜单四 · 模型管理 | 模型文件列表、上传/删除、格式转换（TorchScript、纯权重、配置 JSON、ONNX）与下载 |
| 菜单五 · 模型推理 | 单句/批量翻译、贪心/束搜索、编码器自注意力与解码器交叉注意力热力图、快速 BLEU-4 评估 |

> 原需求中「加载新图片预测」属通用视觉任务模板，本作业为文本翻译，故适配为「加载新文本/文本文件预测并可视化注意力」。

## 5. 模型要点

- **缩放点积注意力**：`softmax(QKᵀ/√d_k + M)V`，√d_k 缩放防止 softmax 饱和；padding 掩码与因果掩码屏蔽无效位置与未来 token。
- **多头注意力**：4 个头并行在不同子空间建模句法/语义对齐，输出拼接后线性投影。
- **正弦位置编码**：`PE(pos,2i)=sin(pos/10000^(2i/d))`，`PE(pos,2i+1)=cos(...)`，注入序列顺序信息。
- **编码器-解码器**：Pre-LN + 残差 + Dropout；解码器含掩码自注意力与交叉注意力（Q 来自解码器，K/V 来自编码器）。
- **训练技巧**：Teacher Forcing、标签平滑 0.1、AdamW、线性 warmup 800 步 + 余弦退火（峰值 lr=8e-4）、长度分桶采样、FP16 混合精度、梯度裁剪、目标端嵌入与输出层权重绑定。
- **推理**：贪心搜索与长度归一化束搜索（beam=4）。

### 实测结果（测试集 1,000 句对，BLEU-4）

| 方向        | 贪心    | Beam=4    | sacrebleu 交叉验证 |
| --------- | ----- | --------- | -------------- |
| 中译英 zh→en | 16.05 | **16.82** | 15.29 (`13a`)  |
| 英译中 en→zh | 19.87 | **20.56** | 19.46 (`zh`)   |

详细原理与实验结果见 [`report/项目报告.md`](report/项目报告.md) 与 [`report/实验报告.html`](report/实验报告.html)。
