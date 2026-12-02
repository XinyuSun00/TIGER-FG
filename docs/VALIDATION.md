# Release validation

The source package was checked with Python 3.13, PyTorch 2.8, torchvision 0.23, Transformers 4.57.6, and pytest. The computations below used compact randomly initialized models on CPU. No benchmark score reproduction is claimed.

| Check | Result |
| --- | --- |
| Automated test suite | 25 passed |
| Text masking, text-conditioned fusion, normalized embeddings | Passed |
| Hard-negative masking and cross-category edge case | Passed |
| ROI Align and spatial-distillation gradients | Passed |
| Identical-distribution KL check | Passed |
| Aspect-preserving preprocessing and deterministic Mosaic | Passed |
| One-to-many metrics and invalid-positive rejection | Passed |
| Tiny DINOv3 register-token handling and independent encoder parameters | Passed |
| Pretrained loading from local model directories, using compact test weights | Passed |
| Strict checkpoint save/reload | Passed |
| Missing SDD-teacher rejection | Passed |
| Alignment initialization followed by retrieval training | Passed |
| Offline example with all five losses | Two optimizer steps completed |
| Two-process CPU training with gradient-preserving feature gathering | Two optimizer steps completed |
| Query/gallery evaluation | Metrics produced |
| Single-query retrieval | Ranked candidates returned |
| Pair-annotation conversion | Query/gallery manifests produced |
| Retrieval-teacher tensor export | Prefix conversion and strict tensor validation passed |
| Hugging Face annotation download at the pinned dataset revision | All eight JSONL files downloaded and converted |
| Dataset selection, local-only mode, LookBench noise and multi-positive relations | Passed |
| Tar extraction and invalid archive member rejection | Passed |
| Combined seven-benchmark evaluation entrypoint | Completed with synthetic image shards and a compact random checkpoint |
| Exact-name public dataset discovery without a stored account identifier | Passed |
| Untracked source, ZIP content, absolute-path, credential, and endpoint scanning | Passed |
| Source release scan | No findings |

The source release contains code, configurations, documentation, tests, and a CI workflow. Generated synthetic data, checkpoints, logs, package installation metadata, and caches are removed before packaging. No manuscript PDF, private training data, or pretrained weights are bundled.

To repeat the portable checks:

```bash
python -m pytest -q
python scripts/make_demo_data.py
python -m tiger_fg.train --config configs/smoke.yaml --max-steps 2
python -m tiger_fg.evaluate \
  --checkpoint outputs/smoke/last.pt \
  --queries data/demo/queries.jsonl --gallery data/demo/gallery.jsonl \
  --data-root data/demo --num-threads 1
python scripts/check_release.py
```

Full-width pretrained training, GPU distributed performance, large-corpus throughput, and the paper's benchmark metrics were not measured in this validation. Research training manifests are currently loaded into memory; plan host memory accordingly when training on large corpora. These execution checks do not replace a full training experiment with the matching data and teachers.

## Published dataset linkage

[Hugging Face evaluation dataset](https://huggingface.co/datasets?search=ECom-RF-IMMR) was verified at commit `cdffdfb99d78d5629a596c0ec5fb7f0f041908a0`. The real annotation conversion produced:

| Prepared benchmark | Queries | Gallery entries |
| --- | ---: | ---: |
| Normal | 100,000 | 100,000 |
| Mosaic | 100,000 | 100,000 |
| eSSPR | 4,541 | 4,717 |
| LookBench aigen streetlook | 160 | 58,805 |
| LookBench aigen studio | 193 | 59,228 |
| LookBench real streetlook | 981 | 61,468 |
| LookBench real studio flat | 1,011 | 62,024 |

Counts reflect query-crop merging and image–text candidate deduplication. Each LookBench gallery includes its subset candidates and the complete published noise annotations. The image-shard extraction and combined evaluator were exercised with small synthetic archives. Full published image shards were not downloaded for this linkage check, and no trained-checkpoint benchmark results are claimed.

## Source sanitization

The source release contains no fixed local absolute paths, personal account identifiers, contact addresses, private network addresses, credentials, or machine-specific endpoints. Dataset discovery uses its public name, and the dataset link uses a public search page without an account namespace. Public backbone identifiers are retained for model loading.

The scanner inspects untracked source files and can also check a ZIP via `--archive`. Findings identify a relative file and rule without printing matched values. The release archive uses normalized timestamps and file attributes, with no extra metadata or comments. Local runtime data and generated caches are excluded.
