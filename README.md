# TIGER-FG

**Text-Guided Implicit Fine-Grained Grounding for E-commerce Retrieval**

[English](README.md) | [简体中文](README_zh-CN.md) | [Hugging Face Dataset](https://huggingface.co/datasets?search=ECom-RF-IMMR)

TIGER-FG retrieves image–text items from a cropped image query. The item encoder uses structured text to select target-relevant visual evidence from a full image. Query and gallery representations are encoded independently, and item boxes are used only during training.

This repository provides a cleaned, modular implementation of the paper's architecture and objectives, with alignment pretraining, retrieval training, Mosaic augmentation, two distillation losses, exact retrieval evaluation, and a synthetic offline example. See [method details](docs/METHOD.md) for the correspondence to the paper and the scope of this release.

## Installation

Use Python 3.10 or later. Install a compatible PyTorch/torchvision build for your CPU or GPU, then run these commands from the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
```

Dependencies are declared in `pyproject.toml`. The release validation uses PyTorch 2.8, torchvision 0.23, and Transformers 4.57.6. Pretrained training uses the DINOv3 ViT-B/16 and Chinese-CLIP ViT-B/16 model identifiers in `configs/`. Obtain access to the backbone weights under their upstream terms before training. After caching the models and tokenizer, the same identifiers can be used offline, or replaced with relative local model directories.

## Run the offline example

These commands need no downloaded model weights or external data. They instantiate actual DINOv3 and Chinese-CLIP text modules with small random configurations, use a byte tokenizer, and exercise all five training losses. The example's random teacher checks execution only.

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

A successful run prints finite losses, writes `outputs/smoke/last.pt`, reports retrieval metrics, and returns ranked item IDs. Its metrics do not measure the paper's performance.

## Published evaluation datasets

The evaluation data are available at [ECom-RF-IMMR on Hugging Face](https://huggingface.co/datasets?search=ECom-RF-IMMR). The download helper discovers the exact dataset name on Hugging Face and links its published image shards and annotations to the evaluator. If the name has multiple matches, select the intended repository with `--repo-id`.

```bash
# Download all four datasets, extract images, and prepare evaluation manifests.
python scripts/download_benchmarks.py --benchmarks all
# Download just one benchmark instead:
python scripts/download_benchmarks.py --benchmarks normal
```

Downloads go to `data/ECom-RF-IMMR`; prepared manifests go to `data/eval/hf`. Images are stored as tar shards upstream and extracted relative to the dataset root, preserving the published annotation paths. Completed shard extraction is cached for repeat runs. The helper defaults to the verified dataset commit `cdffdfb99d78d5629a596c0ec5fb7f0f041908a0`; use `--revision main` to select the current upstream version.

To inspect annotations without downloading images, add `--annotations-only`. To prepare an existing local download without contacting Hugging Face, add `--local-only`. The annotation-only mode does not provide the images needed for evaluation.

| Selection | Source folder | Prepared evaluation folder |
| --- | --- | --- |
| `normal` | `1_ECom_RF_IMMR_Normal` | `normal` |
| `mosaic` | `2_ECom_RF_IMMR_Mosaic` | `mosaic` |
| `esspr` | `3_eSSPR` | `esspr` |
| `lookbench` | `4_LookBench` | `lookbench_aigen_streetlook`, `lookbench_aigen_studio`, `lookbench_real_streetlook`, `lookbench_real_studio_flat` |

LookBench keeps each subset's own positive candidates and adds all entries from `look_bench_noise.jsonl` to its gallery. All relevant items for a query are preserved. Query text and item boxes are excluded from the prepared evaluation manifests. These evaluation annotations are not a replacement for the 10M-pair training corpus.

Run all prepared benchmarks with your trained checkpoint:

```bash
python scripts/evaluate_benchmarks.py \
  --checkpoint outputs/tiger_fg/last.pt --benchmarks all \
  --device cuda --batch-size 64 \
  --output outputs/benchmark_metrics.json
```

The report includes per-benchmark metrics and a query-weighted LookBench aggregate across the four independently evaluated subset galleries. Pass `--benchmarks normal` or another selection to evaluate only that dataset. To use the existing single-benchmark entrypoint directly:

```bash
python -m tiger_fg.evaluate \
  --checkpoint outputs/tiger_fg/last.pt \
  --queries data/eval/hf/normal/queries.jsonl \
  --gallery data/eval/hf/normal/gallery.jsonl \
  --data-root data/ECom-RF-IMMR --device cuda
```

Downloaded files, extracted images, and prepared manifests stay under the ignored `data/` directory and are not included in the GitHub source package.

## Prepare data

All image paths in annotations are relative to the chosen data root. Boxes use pixel coordinates `[x1, y1, x2, y2]`, with positive width and height. Images are padded to a square before resizing, and item boxes are transformed with the image. Do not pre-normalize boxes in the JSONL files.

Training rows in `data/train.jsonl`:

```json
{"query_path":"images/query_0.jpg","query_box":[10,20,110,180],"item_path":"images/item_0.jpg","item_box":[30,40,200,260],"item_title":"Blue cotton shirt","category":"clothing"}
```

The training loader requires `item_box` and `item_title`. `query_box` may be omitted for an already cropped query. The `category` field is required when Mosaic or hard-negative sampling is enabled. Supply the primary category, and include multiple categories for cross-category negatives. If a dataset contains a single category, hard negatives are masked out and Mosaic is skipped. A complete contrastive batch must contain at least two samples; avoid duplicate positives within training batches.

Evaluation uses two files:

```json
{"id":"q0","query_path":"images/query_0.jpg","query_box":[10,20,110,180],"positive_ids":["i0","i1"]}
```

```json
{"id":"i0","item_path":"images/item_0.jpg","item_title":"Blue cotton shirt"}
```

Every ID in `positive_ids` must exist in the gallery. Item boxes and query text are never consumed by retrieval evaluation. Include the complete candidate pool, including distractors, for benchmark comparisons.

Existing five-field pair annotations (`query_path`, `query_box`, `item_path`, `item_box`, `item_title`) and one-to-many annotations with an `item` list can be converted directly:

```bash
python scripts/prepare_benchmark.py \
  --input data/benchmark.jsonl --output data/eval
# For a separate distractor file, add: --noise data/noise.jsonl
```

The converter merges repeated query crops, deduplicates identical image–text candidates, and keeps all positive IDs. It leaves image paths unchanged. The optional `gallery_id` field preserves an existing globally unique candidate ID; per-query `item_id` fields are not used as global IDs.

## Train

1. Place training images and the annotation file under `data/`, and update the relative locations in the YAML files.
2. Pretrain region–text alignment:

   ```bash
   python -m tiger_fg.train --config configs/alignment.yaml
   ```

3. Provide the pretrained image retrieval teacher for similarity-distribution distillation. Its state must match `RetrievalTeacher` in `tiger_fg/model.py`: `encoder.*` plus the two-layer `proj.*` head. An existing tensor checkpoint can be converted with:

   ```bash
   python scripts/convert_teacher.py \
     --input checkpoints/source_teacher.pt \
     --output checkpoints/retrieval_teacher.safetensors
   ```

   The converter accepts tensor dictionaries and tensor-only checkpoint dictionaries, handles common module prefixes and `proj.mlp.*`, validates all tensors strictly, and exports no training metadata. It does not pretrain the teacher. An incompatible architecture needs an explicit adapter.

4. Train the retrieval model:

   ```bash
   python -m tiger_fg.train --config configs/tiger_fg.yaml
   ```

For multiple devices, set `training.batch_size` per process and run:

```bash
torchrun --standalone --nproc_per_node=2 \
  -m tiger_fg.train --config configs/tiger_fg.yaml
```

Negatives are gathered across processes with gradients. Effective batch size is the per-process batch size multiplied by the number of processes. Incomplete batches are dropped. Set `device: cpu` and `precision: float32` for CPU runs, and reduce batch size for limited memory. `--max-steps` provides a short execution check. The saved checkpoint is for inference or weight initialization; it does not resume optimizer/scheduler state.

The main recipe uses 256-dimensional embeddings, eight slots, one mismatched title per item, a 1:1 original/Mosaic mixture, AdamW, a learning rate of `2e-5`, ten epochs, and a cosine schedule with 5% warmup. The alignment-stage duration in its example configuration is a starting setting, since the paper does not specify its full schedule.

For an SDD ablation, set `training.loss_weights.sdd: 0` and remove the teacher checkpoint entry. Set `srd: 0` to disable spatial distillation. Set `mosaic_ratio: 0` for original-image training and `hard_negatives: 0` to disable mismatched-text negatives. The full SDD objective fails explicitly if the required teacher checkpoint is missing.

## Evaluate

```bash
python -m tiger_fg.evaluate \
  --checkpoint outputs/tiger_fg/last.pt \
  --queries data/eval/queries.jsonl --gallery data/eval/gallery.jsonl \
  --data-root data --device cuda --batch-size 64 \
  --ks 1 5 10 --output outputs/evaluation.json
```

Scores are cosine similarities between normalized embeddings. Exact ranking is computed in query chunks rather than allocating the complete query–gallery matrix. This implementation keeps gallery embeddings in host memory and targets research evaluation; large galleries can use the same embeddings with an ANN index.

Metrics are macro-averaged per query and returned as fractions in `[0, 1]`:

| Metric | Definition |
| --- | --- |
| Recall@K | Fraction of all relevant gallery items retrieved in the first K |
| HitRate@K | Whether any relevant item appears in the first K |
| MRR@K | Reciprocal rank of the first relevant item, or zero |
| NDCG@K | Discounted binary relevance, normalized by the ideal ranking |

For one positive per query, Recall and HitRate coincide. For multiple positives, report them separately. Cutoffs larger than the gallery size use the available candidates.

## Repository layout

```text
tiger_fg/       Model, fusion, losses, data, training, inference, metrics
configs/        Alignment, full retrieval, and offline example recipes
scripts/        Synthetic data, annotation conversion, teacher export, release scan
tests/          Architecture, loss, geometry, checkpoint, and metric checks
docs/           Method correspondence and validation record
```

Run `python -m pytest -q` for tests and `python scripts/check_release.py` for a source release scan. Additional private terms can be checked with repeated `--forbid` arguments; matches print locations only.

## Release scope

The training corpus, benchmark images, trained TIGER-FG weights, and pretrained retrieval teacher are not bundled. Full paper-result reproduction requires the matching data, teacher, alignment initialization, and training protocol. This code release has been validated for execution with compact random backbones, including both training stages; it is not a claim that the paper's benchmark numbers have been reproduced in this environment.

This folder is ready to use as a new GitHub repository. Generated data, weights, logs, caches, and local environment files are excluded from the source package. The manuscript PDF is not included. See [validation notes](docs/VALIDATION.md) for the checks performed on this release.
