# TIGER-FG

**Text-Guided Implicit Fine-Grained Grounding for E-commerce Retrieval**  
**面向电商检索的文本引导隐式细粒度定位**

[English](README.md) | [简体中文](README_zh-CN.md) | [Hugging Face Dataset](https://huggingface.co/datasets?search=ECom-RF-IMMR)

TIGER-FG 根据裁剪后的查询图像检索图文商品。商品编码器以结构化文本为引导，从完整商品图中提取目标相关的视觉信息。查询和候选商品独立编码；商品框仅用于训练，建库和检索不需要商品框。

本仓库将论文模型和训练目标整理为独立模块，包含区域—文本对齐预训练、检索训练、Mosaic 增强、双蒸馏、精确检索评测和离线合成示例。代码与论文的对应关系和发布范围见 [方法说明](docs/METHOD.md)。

## 安装

使用 Python 3.10 或更新版本。根据 CPU/GPU 环境安装兼容的 PyTorch 和 torchvision，然后在仓库根目录执行：

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
```

依赖定义在 `pyproject.toml`。本次验证使用 PyTorch 2.8、torchvision 0.23 和 Transformers 4.57.6。预训练模型标识配置在 `configs/` 中，包括 DINOv3 ViT-B/16 与 Chinese-CLIP ViT-B/16。正式训练前，需要按上游模型的使用条款取得权重访问权限。模型及分词器缓存完成后可离线使用，也可以将配置中的模型标识替换为相对本地模型目录。

## 先跑通离线示例

以下命令不需要下载模型或外部数据。示例使用真实的 DINOv3 和 Chinese-CLIP 文本模块，但采用小尺寸随机初始化配置及字节分词器，执行全部五项训练损失。示例中的随机教师仅用于验证程序流程。

```bash
python scripts/make_demo_data.py
python -m tiger_fg.train --config configs/smoke.yaml --max-steps 2
python -m tiger_fg.evaluate \
  --checkpoint outputs/smoke/last.pt \
  --queries data/demo/queries.jsonl \
  --gallery data/demo/gallery.jsonl \
  --data-root data/demo --num-threads 1
python -m tiger_fg.retrieve \
  --checkpoint outputs/smoke/last.pt \
  --gallery data/demo/gallery.jsonl --data-root data/demo \
  --query images/object_0.png --query-box 12 8 56 56 \
  --top-k 3 --num-threads 1
```

正常运行后会输出有限数值的损失、保存 `outputs/smoke/last.pt`、输出评测指标并返回候选商品排序。此示例不代表论文的检索效果。

## 公开评测数据集

评测数据已发布在 Hugging Face：[ECom-RF-IMMR](https://huggingface.co/datasets?search=ECom-RF-IMMR)。下载脚本按完整数据集名称自动定位公开仓库，并将图片分片和标注转换为本仓库评测程序使用的格式；存在多个同名仓库时，可以使用 `--repo-id` 指定。

```bash
# 下载四组评测数据、解包图片并生成评测标注。
python scripts/download_benchmarks.py --benchmarks all
# 如果只需要一个评测集：
python scripts/download_benchmarks.py --benchmarks normal
```

原始文件保存到 `data/ECom-RF-IMMR`，转换后的评测标注保存到 `data/eval/hf`。线上图片以 tar 分片存储，脚本以数据集根目录为基准解包，保持公开标注中的相对路径。解包完成后会缓存状态，重复运行时跳过已完成分片。默认固定到已核验的数据版本 `cdffdfb99d78d5629a596c0ec5fb7f0f041908a0`；如需使用线上最新版本，传入 `--revision main`。

只想查看和转换标注时，追加 `--annotations-only`，不会下载图片。已经在本地下载过数据时，追加 `--local-only`，无需访问 Hugging Face。仅标注模式不包含实际评测需要的图片。

| 选择参数 | 线上目录 | 转换后的评测子目录 |
| --- | --- | --- |
| `normal` | `1_ECom_RF_IMMR_Normal` | `normal` |
| `mosaic` | `2_ECom_RF_IMMR_Mosaic` | `mosaic` |
| `esspr` | `3_eSSPR` | `esspr` |
| `lookbench` | `4_LookBench` | `lookbench_aigen_streetlook`、`lookbench_aigen_studio`、`lookbench_real_streetlook`、`lookbench_real_studio_flat` |

LookBench 的每个子集使用自身正样本候选，并加入 `look_bench_noise.jsonl` 中的全部干扰商品；一个查询对应的多个相关商品会完整保留。转换后的评测标注不包含查询文本和商品框。此处下载的是评测数据，不替代 10M 训练集。

使用已训练的模型统一评测：

```bash
python scripts/evaluate_benchmarks.py \
  --checkpoint outputs/tiger_fg/last.pt --benchmarks all \
  --device cuda --batch-size 64 \
  --output outputs/benchmark_metrics.json
```

结果包含各评测集指标，以及按查询数量加权的 LookBench 汇总指标；四个 LookBench 子集分别在各自候选库中排序。只评测单个数据集时，将选择参数改为 `--benchmarks normal` 或其他名称。也可以继续使用原有单数据集评测入口：

```bash
python -m tiger_fg.evaluate \
  --checkpoint outputs/tiger_fg/last.pt \
  --queries data/eval/hf/normal/queries.jsonl \
  --gallery data/eval/hf/normal/gallery.jsonl \
  --data-root data/ECom-RF-IMMR --device cuda
```

下载文件、解包图片和转换后的标注均保留在已忽略的 `data/` 目录，不会进入 GitHub 源码发布包。

## 数据格式

标注文件中的图片路径必须相对于指定的数据根目录。框采用像素坐标 `[x1, y1, x2, y2]`，宽高必须为正。代码先等比例补白为正方形，再缩放图像，并同步变换商品框。请勿在 JSONL 中提前归一化坐标。

训练文件 `data/train.jsonl` 每行示例：

```json
{"query_path":"images/query_0.jpg","query_box":[10,20,110,180],"item_path":"images/item_0.jpg","item_box":[30,40,200,260],"item_title":"蓝色纯棉衬衫","category":"服装"}
```

训练必须提供 `item_box` 和 `item_title`。如果查询图已经裁剪好，可以省略 `query_box`。启用 Mosaic 或负文本采样时，每条训练数据都必须提供商品主类目 `category`；跨类目负样本需要数据包含多个类目。如果全体样本只有一个类目，代码会屏蔽负文本损失并跳过 Mosaic。每个完整对比学习批次至少包含两个样本，请避免在同一训练批次内混入重复正样本。

评测使用独立查询文件和候选商品文件：

```json
{"id":"q0","query_path":"images/query_0.jpg","query_box":[10,20,110,180],"positive_ids":["i0","i1"]}
```

```json
{"id":"i0","item_path":"images/item_0.jpg","item_title":"蓝色纯棉衬衫"}
```

`positive_ids` 中的 ID 必须存在于候选库。评测不读取商品框，也不使用查询文本。对比基准结果时，需要保留完整候选库及干扰商品。

已有五字段配对数据（`query_path`、`query_box`、`item_path`、`item_box`、`item_title`），以及包含 `item` 列表的一对多数据，都可以直接转换：

```bash
python scripts/prepare_benchmark.py \
  --input data/benchmark.jsonl --output data/eval
# 存在独立干扰商品文件时，追加：--noise data/noise.jsonl
```

转换器会合并相同查询区域、对相同图文候选去重并保留全部正样本关系，图片路径保持原值。可选的 `gallery_id` 字段用于保留全局唯一候选 ID；每条查询内部的 `item_id` 不会被当成全局 ID。

## 训练

1. 将训练图片和标注放入 `data/`，按实际数据位置修改 YAML 中的相对路径。
2. 执行区域—文本对齐预训练：

   ```bash
   python -m tiger_fg.train --config configs/alignment.yaml
   ```

3. 准备用于相似度分布蒸馏的预训练图像检索教师。教师参数必须匹配 `tiger_fg/model.py` 中的 `RetrievalTeacher`：视觉骨干 `encoder.*` 与两层投影头 `proj.*`。已有张量权重可以通过以下命令转换：

   ```bash
   python scripts/convert_teacher.py \
     --input checkpoints/source_teacher.pt \
     --output checkpoints/retrieval_teacher.safetensors
   ```

   转换器接受张量字典及仅含安全张量数据的检查点字典，处理常见模块前缀与 `proj.mlp.*`，严格校验参数完整性，只导出模型张量。该脚本不负责预训练教师；其他教师结构需要显式适配。

4. 执行检索模型训练：

   ```bash
   python -m tiger_fg.train --config configs/tiger_fg.yaml
   ```

多卡训练时，`training.batch_size` 表示每个进程的批大小：

```bash
torchrun --standalone --nproc_per_node=2 \
  -m tiger_fg.train --config configs/tiger_fg.yaml
```

代码通过支持梯度的跨进程聚合扩展对比学习负样本。总批大小为单进程批大小乘以进程数，不完整批次会丢弃。CPU 运行请设置 `device: cpu`、`precision: float32`；显存不足时减小批大小。可使用 `--max-steps` 做短流程验证。保存的检查点支持推理与权重初始化，不包含优化器和调度器续训状态。

主配置采用 256 维嵌入、8 个槽查询、每个商品 1 个错配文本、原图/Mosaic 各占一半、AdamW、`2e-5` 学习率、10 个 epoch，以及 5% warmup 的余弦调度。论文未完整给出对齐预训练的训练周期，示例配置中的周期为可调整的起始设置。

进行消融实验时，可以将 `training.loss_weights.sdd` 设为 `0` 并删除教师路径；将 `srd` 设为 `0` 关闭空间关系蒸馏；将 `mosaic_ratio` 设为 `0` 仅用原图；将 `hard_negatives` 设为 `0` 关闭错配文本负样本。完整 SDD 配置缺少教师权重时会直接报错。

## 评测

```bash
python -m tiger_fg.evaluate \
  --checkpoint outputs/tiger_fg/last.pt \
  --queries data/eval/queries.jsonl --gallery data/eval/gallery.jsonl \
  --data-root data --device cuda --batch-size 64 \
  --ks 1 5 10 --output outputs/evaluation.json
```

代码以归一化嵌入的余弦相似度进行排序，分块处理查询，避免一次分配完整查询—候选相似度矩阵。候选嵌入保存在主机内存中，适合研究评测；更大规模的候选库可以将同样的嵌入接入 ANN 索引。

所有指标按查询求宏平均，返回 `[0, 1]` 范围的小数：

| 指标 | 定义 |
| --- | --- |
| Recall@K | 前 K 个结果包含的相关商品数 / 全部相关商品数 |
| HitRate@K | 前 K 个结果是否至少命中一个相关商品 |
| MRR@K | 首个相关商品排名的倒数，未命中为 0 |
| NDCG@K | 二值相关性的折损累计增益，除以理想排序的增益 |

单正样本场景下 Recall 与 HitRate 相同，一对多场景下二者需要分别报告。K 大于候选库大小时，按实际可用候选计算。

## 目录与检查

```text
tiger_fg/       模型、融合、损失、数据、训练、推理、指标
configs/        对齐训练、完整检索训练、离线示例配置
scripts/        合成数据、标注转换、教师导出、发布扫描
tests/          模型、损失、几何变换、权重与指标测试
docs/           论文对应关系与验证记录
```

运行 `python -m pytest -q` 执行测试，运行 `python scripts/check_release.py` 检查发布源文件。可通过重复传入 `--forbid` 检查额外的私有字段；扫描只输出问题位置。

## 发布范围

本仓库不打包训练语料、基准图片、已训练的 TIGER-FG 权重或预训练检索教师。完整复现论文指标需要对应的数据、教师、对齐初始化和训练协议。本次已验证小尺寸随机骨干的可运行性，覆盖两个训练阶段；这不代表已在当前环境重新复现论文中的基准数值。

此目录可作为新的 GitHub 仓库上传。生成的数据、权重、日志、缓存和本地环境文件不包含在源码发布包中，论文 PDF 也不包含在发布包中。检查结果见 [验证记录](docs/VALIDATION.md)。
