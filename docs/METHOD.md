# Method correspondence

The implementation follows **TIGER-FG: Text-Guided Implicit Fine-Grained Grounding for E-commerce Retrieval**, especially Sections 3.1–3.3 and Appendix G.1.

## Architecture and objectives

| Paper component | Implementation |
| --- | --- |
| Independent DINOv3 query and item encoders | `TigerFG.query_encoder`, `TigerFG.item_encoder` |
| Chinese-CLIP text encoder and alignment head | `text_encoder`, `text_alignment` |
| Text-conditioned learnable slots, Eqs. 2–3 | `ObjectQueryFusion.text_attn`, `blocks`, `slot_score` |
| Complementary appearance branch, Eqs. 4–6 | L2-normalized patch scores, fixed branch weights, residual `token_proj` |
| Region–text alignment, Eqs. 8–9 | `region_alignment`, `text_alignment`, `contrastive` |
| Target-anchored alignment, Eq. 10 | `region_alignment()` loss with detached region features and softplus mismatch penalty |
| Spatial-relational distillation, Eq. 11 | `roi_tokens()`, `spatial_distillation()` |
| Query–item objective, Eqs. 13–14 | `query_item_loss()` with local mismatches and gathered in-batch candidates |
| Similarity-distribution distillation, Eqs. 15–16 | `RetrievalTeacher`, `similarity_distillation()` |
| Weighted joint objective, Eq. 17 | `training_losses()` |

The default loss is:

```text
L = Lq2i + 0.5 Lv2t + 0.1 Li2v + LSRD + LSDD
Li2v = Lpositive + 0.1 Lhard
```

The main contrastive temperature and both SDD temperatures are 0.07. SRD row distributions use unscaled cosine relations as in Eq. 11. ROI Align samples a 5×5 region grid. DINOv3 register tokens are removed using the backbone configuration rather than a hardcoded token offset. Teachers are kept in evaluation mode and have no trainable gradients.

## Refactoring choices

This release consolidates the research code into one model and one trainer. It removes unused projection branches, experiment-specific callbacks, global serialization patches, implicit environment changes, and duplicated entrypoints. Attention masking, box transforms, teacher-state validation, and multi-process feature gathering are explicit.

The complementary visual branch follows the manuscript's L2 normalization and fixed 0.5/0.5 branch mixture. Historical experiment variants with standardized scores or learned branch weights are not exposed. All losses use normalized embeddings, and the weighted sum follows the paper rather than normalizing the sum by the alignment loss weights. SDD uses the query-to-item orientation of Eqs. 15–16. Consequently, historical experiment checkpoints are not directly interchangeable with this refactored model's state dictionary.

The original-image and Mosaic mixture is sampled at the configured probability. Mosaic keeps the target crop's aspect ratio, places it first at a random position, and fits up to three cross-category distractors into disjoint surrounding areas. Query crops, item text, and the target identity remain fixed. This compact augmentation implements the training intent without bundling the original offline benchmark construction pipeline.

The alignment pretraining stage updates the item visual encoder, text encoder, and their alignment heads with a symmetric region–text objective. The query encoder retains its original initialization. The retrieval stage loads the alignment weights, preserving independent query/item parameters. The spatial teacher always uses the original pretrained visual backbone. The SDD teacher must be supplied separately; its MoCo pretraining is outside this release.

Preprocessing uses aspect-preserving square padding, bicubic resize, and ImageNet mean/std for DINOv3. Text uses the matching pretrained tokenizer, except in the tiny offline example. Training assumes one positive per pair; repeated positives in a batch need a separate multi-positive contrastive objective. Evaluation supports multiple relevant candidates and an explicit distractor pool.

## What execution validation establishes

The tiny model uses the same Transformers model classes as the full recipe, with reduced widths and depths. It validates model wiring, attention masks, register-token removal, losses, gradients, checkpoint reload, retrieval, and distributed aggregation without downloading weights. It does not validate the quality of any trained representation.

The paper's full result requires its training data, pretrained retrieval teacher, alignment initialization, evaluation pool, and matched training settings. The provided configurations document the main published hyperparameters. Alignment-stage duration, exact preprocessing choices, and legacy checkpoint conversion require care when matching an earlier experiment.
