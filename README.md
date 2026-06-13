# OV-AVEL: Open-Vocabulary Audio-Visual Event Localization

Custom architecture (`Tunable_OV_AVEL`) for open-vocabulary audio-visual event localization, built on top of frozen ImageBind embeddings, with cross-modal attention, SwiGLU temporal adapters, focal loss, and temperature-scaled contrastive classification.

## Files

- `model.py` — `Tunable_OV_AVEL` architecture: SwiGLU-based temporal adapters, cross-modal attention ("Audio asks Vision"), and temporal smoothing via depthwise Conv1d.
- `dataloader.py` — `AutoPairedDataset`: auto-discovers preprocessed ImageBind audio/visual features, pairs them with JSON ground truth labels and text embeddings.
- `extract_text.py` — Generates ImageBind text embeddings for all category names (`real_text_embeddings.pt`).
- `train.py` — Training loop with Focal Loss + in-batch contrastive classification loss, and strict paper-style evaluation (Segment Accuracy, Segment F1, Event F1).

## Setup

1. Preprocess the OV-AVEBench dataset into ImageBind audio/visual feature tensors under:
   ```
   extracted_features/ovave_dataset_preprocessed/test/{video,audio}/<category>/<vid_id>/
   ```
2. Place ground truth annotations at `meta_anno_files/released_ovavel_dataset_anno.json`.
3. Place the seen-class list at `meta_anno_files/ovave_train_close_categories.csv`.
4. Run `python extract_text.py` to generate `real_text_embeddings.pt`.
5. Run `python train.py`.

## Results (V2_SwiGLU_WideBrain, 12 epochs)

| Method  | SEEN (Acc/Seg/Eve/Avg) | UNSEEN (Acc/Seg/Eve/Avg) | TOTAL (Acc/Seg/Eve/Avg) |
|---------|------------------------|---------------------------|--------------------------|
| Epoch 12 | 80.3 / 78.3 / 67.5 / 75.4 | 85.0 / 81.7 / 72.9 / 79.9 | 83.6 / 80.8 / 71.3 / 78.6 |

Final mAP-based metrics: Seen 60.24%, Unseen 59.41%, Total 60.20%.
