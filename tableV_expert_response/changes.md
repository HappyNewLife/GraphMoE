# TABLE V experiment change log

- `TABLEV-NEW` — added `plan-tableV.md`, `extract_tableV.py`, and `render_tableV.py` inside this isolated experiment directory.
- `TABLEV-UPDATE` — clarified the coordinate system before running: score source part labels against expert maps on the 32×32 latent grid produced from the model's 256×256 square segmentation input, then display the paired generated image at 128×256.
- `TABLEV-UPDATE` — corrected categorical-mask reading to preserve palette label IDs, fixed the per-channel centering dimensions, and selected a local CJK font with short plot labels after smoke-run and visual review.
- `TABLEV-UPDATE` — mask-check panels show the source RGB image and its own transformed label map together, so the visual check does not imply that generated samples retain source-pixel alignment.
- `TABLEV-UPDATE` — pre-blended part colors into the mask-check panels for reliable visibility in the exported figure.
- `TABLEV-RESULT` — completed 60 CPU samples with 035 epoch 1600; 40 fixed-seed random pairs plus 20 accessory-positive pairs. Generated raw and sorted 10×5 tables, per-image CSV, sample manifest, summary/config metadata, a numeric PNG table, and four paired mask-check examples.
- No original FinalDiT model, training, dataset, or sampling source file has been edited.
