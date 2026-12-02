# TABLEV-NEW: expert part-response experiment, isolated from original project scripts.
"""Extract a small, reproducible table of pre-graph expert part responses."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from torchvision.transforms import InterpolationMode


PARTS = ["torso_upperwear", "arm_hand_approx", "leg_lowerwear", "footwear", "accessories"]
PART_LABELS = {
    "torso_upperwear": [1, 2, 4, 21],
    "arm_hand_approx": [15, 19],
    "leg_lowerwear": [3, 5, 6, 4, 21, 15],
    "footwear": [11, 18],
    "accessories": [7, 8, 9, 10, 12, 16, 17, 20, 22, 23],
}
EXPERIMENT_TAG = "TABLEV-NEW"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--data-root", type=Path, default=Path("/data1/tychen/zrwang/data/data/DeepFashion_10336"))
    parser.add_argument(
        "--checkpoint", type=Path,
        default=Path(__file__).resolve().parents[1] / "results/035-DiT-XL-2-images-GraphMoE&T+Struct-Deep256-256-batch12/checkpoints/epoch_1600.pt",
    )
    parser.add_argument("--generated-dir", type=Path, default=Path(__file__).resolve().parents[1] / "035-DiT-XL-2-images-GraphMoE&T+Struct-DF256")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "outputs")
    parser.add_argument("--random-count", type=int, default=40)
    parser.add_argument("--accessory-count", type=int, default=20)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--max-images", type=int, default=80)
    return parser.parse_args()


def build_caption_map(data_root: Path) -> dict[str, str]:
    path = data_root / "captions_llava_v1.5_7b_withAttributes.npz"
    data = np.load(path, allow_pickle=False)
    captions: dict[str, str] = {}
    for filename, description in zip(data["filenames"], data["descriptions"]):
        name = str(filename)
        pieces = str(description).split(".")
        # Follow BaseTrainDeepFashion: appearance clauses 1 and 2, with safe fallback.
        selected = [pieces[i].strip() for i in (1, 2) if i < len(pieces) and pieces[i].strip()]
        if selected:
            captions[name] = ". ".join(selected) + "."
    return captions


def image_stem(filename: str) -> str:
    return Path(filename).stem


def read_label_ids(label_path: Path, size: tuple[int, int]) -> np.ndarray:
    with Image.open(label_path) as im:
        indexed = im if im.mode in {"P", "L", "I"} else im.convert("L")
        resized = indexed.resize(size, Image.Resampling.NEAREST)
        return np.asarray(resized, dtype=np.uint8)


def find_accessory_pixels(label_path: Path) -> int:
    array = read_label_ids(label_path, (32, 32))
    return int(np.isin(array, PART_LABELS["accessories"]).sum())


def select_samples(args: argparse.Namespace, captions: dict[str, str]) -> tuple[list[dict], list[dict]]:
    generated = {f.name for f in args.generated_dir.iterdir() if f.suffix.lower() in {".png", ".jpg", ".jpeg"}}
    seg_condition = {p.name: p for p in (args.data_root / "segm").glob("*_segm.png")}
    seg_labels = {p.name.split("_segm_")[0] + ".png": p for p in (args.data_root / "segm_labels_10336").glob("*_segm_*.png")}

    candidates = []
    for filename in generated:
        stem = image_stem(filename)
        label_path = seg_labels.get(filename)
        condition_path = seg_condition.get(stem + "_segm.png")
        if filename in captions and label_path is not None and condition_path is not None:
            candidates.append({
                "filename": filename,
                "image_path": str(args.data_root / "images" / filename),
                "generated_path": str(args.generated_dir / filename),
                "condition_path": str(condition_path),
                "label_path": str(label_path),
            })

    rng = random.Random(args.seed)
    candidates.sort(key=lambda x: x["filename"])
    rng.shuffle(candidates)
    random_set = candidates[:args.random_count]
    selected_names = {x["filename"] for x in random_set}

    accessory_set = []
    for item in candidates[args.random_count:]:
        if find_accessory_pixels(Path(item["label_path"])) >= 16:
            accessory_set.append(item)
            selected_names.add(item["filename"])
            if len(accessory_set) >= args.accessory_count:
                break

    if len(random_set) < args.random_count:
        raise RuntimeError(f"Only {len(random_set)} matched random images; expected {args.random_count}.")
    if len(accessory_set) < args.accessory_count:
        print(f"Only found {len(accessory_set)} extra accessory-positive matches (requested {args.accessory_count}).")

    samples = []
    for item in random_set:
        samples.append({**item, "stratum": "random"})
    for item in accessory_set:
        samples.append({**item, "stratum": "accessory_positive"})
    if len(samples) > args.max_images:
        raise RuntimeError(f"Sample count {len(samples)} exceeds the configured cap {args.max_images}.")
    return samples, candidates


def make_part_masks(label_array: np.ndarray) -> dict[str, torch.Tensor]:
    labels = torch.from_numpy(label_array.astype(np.int64, copy=False))
    person = labels > 0
    ys, xs = torch.where(person)
    masks = {part: torch.zeros_like(person) for part in PARTS}
    if ys.numel() == 0:
        return masks

    y_min, y_max = int(ys.min()), int(ys.max())
    body_height = max(1, y_max - y_min + 1)
    y_rel = (torch.arange(labels.shape[0], dtype=torch.float32) - y_min) / body_height
    upper = y_rel < 0.60
    lower = ~upper

    masks["torso_upperwear"] = torch.isin(labels, torch.tensor([1, 2]))
    dress = torch.isin(labels, torch.tensor([4, 21]))
    masks["torso_upperwear"] |= dress & upper[:, None]

    skin = labels == 15
    masks["arm_hand_approx"] = (skin & (y_rel >= 0.20)[:, None] & upper[:, None]) | (labels == 19)
    masks["leg_lowerwear"] = torch.isin(labels, torch.tensor([3, 5, 6]))
    masks["leg_lowerwear"] |= dress & lower[:, None]
    masks["leg_lowerwear"] |= skin & lower[:, None]
    masks["footwear"] = torch.isin(labels, torch.tensor([11, 18]))
    masks["accessories"] = torch.isin(labels, torch.tensor(PART_LABELS["accessories"]))

    # Keep the five scoring regions disjoint, in the documented column order.
    occupied = torch.zeros_like(person)
    for part in PARTS:
        masks[part] &= ~occupied
        occupied |= masks[part]
    return masks


def write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def load_models(args: argparse.Namespace):
    project_root = args.project_root.resolve()
    sys.path.insert(0, str(project_root))
    from diffusers.models import AutoencoderKL
    from models import MoEConditionFuser, SegLatentProcessor
    from transformers import T5EncoderModel, T5Tokenizer

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state = checkpoint["model"]
    seg_prefix = "seg_latent_processor."
    moe_prefix = "condition_fuser."
    seg_state = {k[len(seg_prefix):]: v for k, v in state.items() if k.startswith(seg_prefix)}
    moe_state = {k[len(moe_prefix):]: v for k, v in state.items() if k.startswith(moe_prefix)}
    if not seg_state or not moe_state:
        raise RuntimeError("Checkpoint is missing the segmentation processor or expert fuser weights.")

    seg_processor = SegLatentProcessor(in_channels=4, out_channels=1152)
    load_seg = seg_processor.load_state_dict(seg_state, strict=True)
    fuser = MoEConditionFuser(seg_channels=1152, text_dim=768, out_dim=1152, num_experts=10)
    load_moe = fuser.load_state_dict(moe_state, strict=True)
    experts = len(fuser.experts)
    if experts != 10:
        raise RuntimeError(f"Expected 10 experts from checkpoint, found {experts}.")
    del state, checkpoint, seg_state, moe_state
    gc.collect()

    vae = AutoencoderKL.from_pretrained(
        str(project_root / "stabilityai/sd-vae-ft-ema"), local_files_only=True
    ).eval()
    t5_path = project_root / "model/T5"
    tokenizer = T5Tokenizer.from_pretrained(str(t5_path), local_files_only=True, legacy=False)
    text_encoder = T5EncoderModel.from_pretrained(str(t5_path), local_files_only=True).eval()
    seg_processor.eval()
    fuser.eval()
    return vae, tokenizer, text_encoder, seg_processor, fuser, experts, load_seg, load_moe


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cpu")

    captions = build_caption_map(args.data_root)
    samples, candidate_pool = select_samples(args, captions)
    manifest = {
        "experiment": EXPERIMENT_TAG,
        "seed": args.seed,
        "random_count_requested": args.random_count,
        "accessory_count_requested": args.accessory_count,
        "candidate_pool": len(candidate_pool),
        "samples": samples,
    }
    (args.output_dir / "samples.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Matched candidates: {len(candidate_pool)}; selected samples: {len(samples)}", flush=True)

    vae, tokenizer, text_encoder, seg_processor, fuser, experts, load_seg, load_moe = load_models(args)
    print(f"Loaded 035 submodules on CPU: experts={experts}, seg={load_seg}, fuser={load_moe}", flush=True)

    transform_condition = transforms.Compose([
        transforms.Resize((256, 256), interpolation=InterpolationMode.BICUBIC, antialias=True),
        transforms.ToTensor(),
        transforms.Normalize([0.5] * 3, [0.5] * 3),
    ])
    sums = {part: torch.zeros(experts, dtype=torch.float64) for part in PARTS}
    counts = {part: torch.zeros(experts, dtype=torch.int64) for part in PARTS}
    per_image_rows = []
    sample_visuals = []
    hooks = []
    captured: dict[int, torch.Tensor] = {}
    for expert_index, expert in enumerate(fuser.experts):
        def capture(_module, _inputs, output, expert_index=expert_index):
            captured[expert_index] = output[0].detach().to(device="cpu", dtype=torch.float32)
        hooks.append(expert.register_forward_hook(capture))

    start = time.time()
    for image_index, item in enumerate(samples, start=1):
        filename = item["filename"]
        with Image.open(item["condition_path"]) as condition_image:
            condition = transform_condition(condition_image.convert("RGB")).unsqueeze(0)
        label_256 = read_label_ids(Path(item["label_path"]), (256, 256))
        label_array = np.asarray(Image.fromarray(label_256).resize((32, 32), Image.Resampling.NEAREST), dtype=np.uint8)
        masks = make_part_masks(label_array)
        union = torch.zeros((32, 32), dtype=torch.bool)
        for mask in masks.values():
            union |= mask
        if int(union.sum()) < 16:
            print(f"[{image_index}/{len(samples)}] skip {filename}: too few scored pixels", flush=True)
            continue

        pieces = captions[filename].split(".")
        selected_text = [pieces[i].strip() for i in (1, 2) if i < len(pieces) and pieces[i].strip()]
        text = ". ".join(selected_text) + "."
        tokenized = tokenizer(text, return_tensors="pt", truncation=True, padding=True)

        with torch.inference_mode():
            segmentation_latent = vae.encode(condition).latent_dist.sample().mul_(0.18215)
            segmentation_features = seg_processor(segmentation_latent)
            text_features = text_encoder(**tokenized).last_hidden_state
            captured.clear()
            fuser(segmentation_features, text_features)

        if len(captured) != experts:
            raise RuntimeError(f"Expected {experts} expert responses, captured {len(captured)} on {filename}.")

        image_expert_scores: dict[str, list[float | None]] = {part: [None] * experts for part in PARTS}
        for expert_index in range(experts):
            feature = captured[expert_index][0]
            center = feature[:, union].mean(dim=1)
            spatial_response = (feature - center[:, None, None]).square().mean(dim=0).sqrt()
            foreground_mean = spatial_response[union].mean()
            if not torch.isfinite(foreground_mean) or float(foreground_mean) <= 1e-8:
                continue
            normalized = spatial_response / foreground_mean
            for part in PARTS:
                mask = masks[part]
                if int(mask.sum()) < 2:
                    continue
                score = float(normalized[mask].mean())
                if np.isfinite(score):
                    sums[part][expert_index] += score
                    counts[part][expert_index] += 1
                    image_expert_scores[part][expert_index] = score

        row = [filename, item["stratum"]]
        for part in PARTS:
            for expert_index in range(experts):
                row.append(image_expert_scores[part][expert_index])
        per_image_rows.append(row)

        # Retain a few generated-image/mask pairs for a quick visual sanity check.
        if len(sample_visuals) < 4:
            sample_visuals.append({"filename": filename, "source_path": item["image_path"], "label_256": label_256})

        del condition, condition_image, segmentation_latent, segmentation_features, text_features, tokenized, captured
        captured = {}
        gc.collect()
        print(f"[{image_index}/{len(samples)}] {filename} ({item['stratum']}); elapsed {time.time()-start:.1f}s", flush=True)

    for hook in hooks:
        hook.remove()

    raw_rows = []
    normalized_rows = []
    for expert_index in range(experts):
        values = []
        for part in PARTS:
            values.append(float(sums[part][expert_index] / counts[part][expert_index]) if counts[part][expert_index] else None)
        raw_rows.append([f"Expert {expert_index + 1:02d}", *values])
        valid = [v if v is not None else 0.0 for v in values]
        denominator = sum(valid)
        normalized_rows.append([100.0 * v / denominator if denominator > 0 else 0.0 for v in valid])

    raw_header = ["expert", *PARTS]
    write_csv(args.output_dir / "tableV_raw.csv", raw_header, raw_rows)
    write_csv(args.output_dir / "per_image_response.csv", ["filename", "stratum", *[f"{part}_expert_{e+1:02d}" for part in PARTS for e in range(experts)]], per_image_rows)

    order = []
    for expert_index, values in enumerate(normalized_rows):
        peak_index = max(range(len(PARTS)), key=lambda p: values[p])
        order.append((peak_index, -values[peak_index], expert_index))
    order.sort()
    processed_rows = [[f"Expert {expert_index + 1:02d}", *normalized_rows[expert_index]] for _, _, expert_index in order]
    write_csv(args.output_dir / "tableV_processed.csv", raw_header, processed_rows)

    valid_per_part = {part: int(max(counts[part]).item()) if len(samples) else 0 for part in PARTS}
    summary = {
        "experiment": EXPERIMENT_TAG,
        "checkpoint": str(args.checkpoint),
        "device": "cpu",
        "seed": args.seed,
        "num_experts": experts,
        "feature_grid": [32, 32],
        "display_size_wh": [128, 256],
        "parts": PARTS,
        "part_labels": PART_LABELS,
        "valid_image_counts_by_part": {part: int(max(counts[part]).item()) for part in PARTS},
        "samples_processed": len(per_image_rows),
        "samples_requested": len(samples),
        "sample_strata": {key: sum(item["stratum"] == key for item in samples) for key in {item["stratum"] for item in samples}},
        "expert_order_by_peak_part": [f"Expert {expert_index + 1:02d}" for _, _, expert_index in order],
        "row_sums_percent": [round(sum(row[1:]), 8) for row in processed_rows],
        "normalization": "per image/expert RMS spatial deviation divided by mean response on union of five masks; average per region; normalize each expert row to 100 percent",
        "notes": "Part scores average only images where that part is present; per-image scores retained for uncertainty and coverage checks.",
        "elapsed_seconds": round(time.time() - start, 2),
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    config = {"experiment": EXPERIMENT_TAG, "command_arguments": {k: str(v) for k, v in vars(args).items()}, "mask_source_grid": [256, 256], "mask_score_grid": [32, 32], "mask_display_grid": [256, 128], "part_labels": PART_LABELS}
    (args.output_dir / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")

    # Save mask-check panels using generated samples with matching source names.
    if sample_visuals:
        os.environ.setdefault("MPLCONFIGDIR", "/tmp/tableV_mplconfig")
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, len(sample_visuals), figsize=(3 * len(sample_visuals), 6))
        if len(sample_visuals) == 1:
            axes = [axes]
        palette = np.array([[0, 0, 0], [255, 110, 70], [60, 200, 120], [40, 130, 250], [255, 215, 40], [190, 90, 230]], dtype=np.uint8)
        for ax, vis in zip(axes, sample_visuals):
            with Image.open(vis["source_path"]) as im:
                base = np.asarray(im.convert("RGB").resize((256, 256), Image.Resampling.BICUBIC), dtype=np.float32)
            masks_display = make_part_masks(vis["label_256"])
            for idx, part in enumerate(PARTS, start=1):
                mask = masks_display[part].numpy()
                base[mask] = 0.60 * base[mask] + 0.40 * palette[idx].astype(np.float32)
            ax.imshow(base.astype(np.uint8))
            ax.set_title(vis["filename"].split(".png")[0][-23:], fontsize=7)
            ax.axis("off")
        fig.suptitle("TABLEV-NEW: source-part masks after the 256x256 condition transform", fontsize=11)
        fig.tight_layout()
        mask_dir = args.output_dir / "mask_checks"
        mask_dir.mkdir(exist_ok=True)
        fig.savefig(mask_dir / "sample_masks.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    print("Valid image counts by part:", valid_per_part)
    print("Raw table:      ", args.output_dir / "tableV_raw.csv")
    print("Processed table:", args.output_dir / "tableV_processed.csv")
    print("Elapsed seconds:", round(time.time() - start, 1))


if __name__ == "__main__":
    main()
