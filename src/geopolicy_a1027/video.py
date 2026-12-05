"""Compare SAM 2 video memory with independent SAM 2 image prompts."""

import argparse
import hashlib
import json
import subprocess
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from .video_protocol import (
    CAMERA,
    GAP_FRAMES,
    MIN_MASK_PIXELS,
    PRE_FRAMES,
    controlled_occlusion,
    cube_center,
    mask_box,
    replay_clip,
)

DEFAULT_EPISODES = tuple(range(100008, 100024))
DEMO_EPISODE = 100012
SAM_REVISION = "2b90b9f5ceec907a1c18123530e92e794ad901a4"
SAM_CHECKPOINT_SHA256 = "7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69"
SAM_CONFIG = "configs/sam2.1/sam2.1_hiera_t.yaml"
RECOVERY_START = PRE_FRAMES + GAP_FRAMES
RECOVERY_FRAMES = 5
COLOR_DISTANCE = 0.18


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def chromaticity(rgb):
    rgb = rgb.astype(np.float32)
    return rgb / np.maximum(rgb.sum(axis=-1, keepdims=True), 1)


def color_reference(rgb, first_mask):
    # Brightness-invariant reference learned only from the first RGB and its prompt.
    return np.median(chromaticity(rgb)[first_mask], axis=0)


def framewise_box(rgb, reference):
    candidate = np.linalg.norm(chromaticity(rgb) - reference, axis=-1) < COLOR_DISTANCE
    labels, count = ndimage.label(candidate)
    if not count:
        return None
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    largest = sizes.argmax()
    if sizes[largest] < MIN_MASK_PIXELS:
        return None
    return mask_box(labels == largest, padding=2).astype(np.float32)


class SamPair:
    def __init__(self, source, deps, checkpoint, device):
        if sha256(checkpoint) != SAM_CHECKPOINT_SHA256:
            raise ValueError(f"SAM 2.1 Hiera-Tiny checkpoint SHA-256 mismatch: {checkpoint}")
        version = subprocess.run(
            ["git", "-C", str(source), "rev-parse", "HEAD"],
            check=True, capture_output=True, text=True,
        ).stdout.strip()
        if version != SAM_REVISION:
            raise ValueError(f"Expected SAM 2 revision {SAM_REVISION}, found {version}")
        if deps is not None:
            sys.path.insert(0, str(deps.resolve()))
        sys.path.insert(0, str(source.resolve()))
        import torch
        from sam2.build_sam import build_sam2, build_sam2_video_predictor
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        self.torch = torch
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Use --device cpu for CPU inference.")
        self.video = build_sam2_video_predictor(
            SAM_CONFIG, str(checkpoint), device=self.device, apply_postprocessing=False
        )
        self.image = SAM2ImagePredictor(build_sam2(
            SAM_CONFIG, str(checkpoint), device=self.device, apply_postprocessing=False
        ))

    def metadata(self):
        gpu = self.torch.cuda.get_device_name(self.device) if self.device.type == "cuda" else None
        return {
            "model": "SAM 2.1 Hiera-Tiny", "source_commit": SAM_REVISION,
            "checkpoint_sha256": SAM_CHECKPOINT_SHA256, "model_input_px": self.video.image_size,
            "torch": self.torch.__version__, "device": str(self.device), "gpu": gpu,
            "precision": "bfloat16 autocast" if gpu else "float32", "postprocessing": False,
        }

    def autocast(self):
        if self.device.type == "cuda":
            return self.torch.autocast(device_type="cuda", dtype=self.torch.bfloat16)
        return nullcontext()

    def track(self, folder, prompt):
        with self.torch.inference_mode(), self.autocast():
            state = self.video.init_state(video_path=str(folder), offload_video_to_cpu=True)
            self.video.add_new_mask(state, frame_idx=0, obj_id=1, mask=prompt)
            masks = {
                frame: (mask[0, 0] > 0).cpu().numpy()
                for frame, _, mask in self.video.propagate_in_video(state, start_frame_idx=0)
            }
        return np.stack([masks[frame] for frame in range(len(masks))])

    def segment(self, frames, prompt, indices):
        reference = color_reference(frames[0], prompt)
        output = {}
        with self.torch.inference_mode(), self.autocast():
            for idx in indices:
                rgb = frames[idx]
                box = framewise_box(rgb, reference)
                if box is None:
                    output[idx] = np.zeros_like(prompt)
                    continue
                self.image.set_image(rgb)
                masks, scores, _ = self.image.predict(box=box, multimask_output=True)
                output[idx] = masks[scores.argmax()].astype(bool)
        return output


def jpeg_input(folder, rgb):
    # Both predictors see the same encoded frames. The official video API expects JPEGs.
    folder.mkdir()
    decoded = []
    for i, frame in enumerate(rgb):
        path = folder / f"{i:04d}.jpg"
        Image.fromarray(frame).save(path, quality=100, subsampling=0)
        with Image.open(path) as image:
            decoded.append(np.asarray(image))
    return np.stack(decoded)


def score_masks(clip, masks, depth, truth, phase, method):
    rows = []
    for i, mask in enumerate(masks):
        union = (mask | truth[i]).sum()
        iou = float((mask & truth[i]).sum() / union) if union else None
        center = cube_center(mask, depth[i], clip.intrinsic[i], clip.base_from_camera[i])
        center_error_mm = None
        if center is not None:
            center_error_mm = float(1e3 * np.linalg.norm(center - clip.centers_base[i]))
        rows.append({
            "episode_id": clip.episode_id, "frame": int(clip.frames[i]), "clip_frame": i,
            "condition": phase, "method": method, "visible_pixels": int(truth[i].sum()),
            "predicted_pixels": int(mask.sum()), "iou": iou,
            "center_base_m": center.tolist() if center is not None else None,
            "center_error_mm": center_error_mm,
        })
    return rows


def average(values):
    return float(np.mean(values)) if len(values) else None


def scene_bootstrap(values):
    if not values:
        return None
    values = np.asarray(values)
    choices = np.random.default_rng(2027).integers(len(values), size=(2000, len(values)))
    return np.quantile(values[choices].mean(axis=1), [0.025, 0.975]).tolist()


def aggregate(rows):
    def pair(method, condition, frames):
        return [r for r in rows if r["condition"] == condition and r["method"] == method
                and r["clip_frame"] in frames]

    def metrics(visible):
        errors = [r["center_error_mm"] for r in visible if r["center_error_mm"] is not None]
        return {
            "frames": len(visible), "centers": len(errors),
            "center_mean_mm": average(errors), "center_median_mm": float(np.median(errors)) if errors else None,
            "mask_mean_iou": average([r["iou"] or 0 for r in visible]),
            "success_iou_0_5_and_center_50mm": sum(
                (r["iou"] or 0) >= 0.5 and r["center_error_mm"] is not None and r["center_error_mm"] <= 50
                for r in visible
            ),
        }

    recovery = {}
    for condition in ("controlled_occlusion", "clean"):
        recovery[condition] = {}
        for label, horizon in (("first_frame", 1), ("first_five_frames", RECOVERY_FRAMES)):
            frames = range(RECOVERY_START, RECOVERY_START + horizon)
            video = pair("video", condition, frames)
            image = pair("framewise", condition, frames)
            by_key = {(r["episode_id"], r["frame"]): r for r in image}
            paired = []
            for row in video:
                baseline = by_key[row["episode_id"], row["frame"]]
                if row["center_error_mm"] is not None and baseline["center_error_mm"] is not None:
                    paired.append((row, baseline))
            deltas = {}
            for row, baseline in paired:
                delta = row["center_error_mm"] - baseline["center_error_mm"]
                deltas.setdefault(row["episode_id"], []).append(delta)
            recovery[condition][label] = {
                "video": metrics(video), "framewise": metrics(image),
                "common_center_frames": len(paired),
                "paired_video_minus_framewise_mm": average([
                    a["center_error_mm"] - b["center_error_mm"] for a, b in paired
                ]),
                "scene_bootstrap_95pct_mm": scene_bootstrap([average(diff) for diff in deltas.values()]),
            }
    hidden = {}
    for method in ("video", "framewise"):
        selected = pair(method, "controlled_occlusion", range(PRE_FRAMES, RECOVERY_START))
        hidden[method] = {
            "frames": len(selected),
            "false_masks_ge_4_pixels": sum(r["predicted_pixels"] >= MIN_MASK_PIXELS for r in selected),
            "false_centers": sum(r["center_base_m"] is not None for r in selected),
        }
    return {"recovery": recovery, "fully_hidden": hidden}


def overlay(rgb, mask, tint):
    rgb = rgb.copy()
    rgb[mask] = (0.50 * rgb[mask] + 0.50 * np.asarray(tint)).astype(np.uint8)
    return Image.fromarray(rgb).resize((256, 256), Image.Resampling.NEAREST)


def save_demo(output, clip, rgb, truth, predictions, rows):
    keyed_rows = {
        (r["method"], r["clip_frame"]): r for r in rows if r["condition"] == "controlled_occlusion"
    }

    def draw(i):
        board = Image.new("RGB", (800, 314), "#101922")
        pen = ImageDraw.Draw(board)
        state = "AVANT" if i < PRE_FRAMES else "OCCULTATION" if i < RECOVERY_START else "REAPPARITION"
        pen.text((10, 7), f"Scene {clip.episode_id}   |   Image {clip.frames[i]}   |   {state}", fill="#f3f6f7")
        panes = [
            ("RGB et masque de reference", truth[i], (119, 234, 133)),
            ("SAM 2 video", predictions["video"][i], (55, 193, 244)),
            ("SAM 2 image par image", predictions["framewise"][i], (255, 171, 83)),
        ]
        for j, (label, mask, tint) in enumerate(panes):
            x = 8 + j * 264
            pen.text((x, 26), label, fill="#f3f6f7")
            board.paste(overlay(rgb[i], mask, tint), (x, 43))
        for j, method in enumerate(("video", "framewise"), 1):
            error = keyed_rows[method, i]["center_error_mm"]
            label = ("Centre non estime" if error is None else
                     "Fausse detection" if not truth[i].any() else f"Erreur 3D  {error:.1f} mm")
            pen.text((8 + j * 264, 301), label, fill="#f3f6f7")
        return board

    screens = [draw(i) for i in range(len(rgb))]
    screens[0].save(output / "tracking.gif", save_all=True, append_images=screens[1:], duration=100, loop=0)
    sheet = Image.new("RGB", (800, 942))
    for j, i in enumerate([PRE_FRAMES - 1, PRE_FRAMES + GAP_FRAMES // 2, RECOVERY_START]):
        sheet.paste(screens[i], (0, 314 * j))
    sheet.save(output / "tracking.png")


def run_episode(models, clip, output, demo):
    gap = range(PRE_FRAMES, RECOVERY_START)
    rgb_hidden, depth_hidden, mask_hidden, plane = controlled_occlusion(clip)
    with TemporaryDirectory(prefix="sam2-") as tmp:
        folders = {key: Path(tmp) / key for key in ("clean", "controlled_occlusion")}
        clean = jpeg_input(folders["clean"], clip.rgb)
        hidden = jpeg_input(folders["controlled_occlusion"], rgb_hidden)
        prompt = clip.masks[0]
        image_clean = {0: prompt, **models.segment(clean, prompt, range(1, len(clean)))}
        image_hidden = {**image_clean, **models.segment(hidden, prompt, gap)}
        predictions = {
            key: {"video": models.track(folders[key], prompt), "framewise": np.stack(list(images.values()))}
            for key, images in (("clean", image_clean), ("controlled_occlusion", image_hidden))
        }
    rows = []
    for condition, depth, truth in (
        ("clean", clip.depth, clip.masks), ("controlled_occlusion", depth_hidden, mask_hidden),
    ):
        for method, masks in predictions[condition].items():
            rows.extend(score_masks(clip, masks, depth, truth, condition, method))
    np.savez_compressed(
        output / f"masks_{clip.episode_id}.npz", frames=clip.frames, true_centers_base_m=clip.centers_base,
        truth_clean=clip.masks, truth_controlled_occlusion=mask_hidden, **{
            f"{method}_{condition}": masks
            for condition, methods in predictions.items() for method, masks in methods.items()
        },
    )
    if demo:
        save_demo(output, clip, rgb_hidden, mask_hidden, predictions["controlled_occlusion"], rows)
    dislocation_mm = 1e3 * np.linalg.norm(
        clip.centers_base[RECOVERY_START] - clip.centers_base[PRE_FRAMES - 1]
    )
    return rows, {
        "episode_id": clip.episode_id, "source_file": clip.source_path.name,
        "source_sha256": sha256(clip.source_path), "natural_occlusion_audit": clip.natural_audit,
        "clip_start_frame": int(clip.frames[0]), "occlusion_start_frame": int(clip.frames[PRE_FRAMES]),
        "recovery_start_frame": int(clip.frames[RECOVERY_START]), "cube_displacement_across_gap_mm": float(dislocation_mm),
        "synthetic_plane": plane,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sam2-source", type=Path, required=True)
    parser.add_argument("--sam2-deps", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--episode-ids", type=int, nargs="+", default=DEFAULT_EPISODES)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    ids = list(args.episode_ids)
    if not set(ids).issubset(DEFAULT_EPISODES) or len(set(ids)) != len(ids):
        parser.error("Pass distinct held-out IDs from 100008 to 100023")
    demo = DEMO_EPISODE if DEMO_EPISODE in ids else ids[0]
    args.output.mkdir(parents=True, exist_ok=True)
    models = SamPair(args.sam2_source, args.sam2_deps, args.checkpoint, args.device)
    results = []
    episodes = []
    for seed in ids:
        start = time.perf_counter()
        clip = replay_clip(args.dataset / f"episode_{seed:06d}.h5", seed)
        rows, episode = run_episode(models, clip, args.output, seed == demo)
        results.extend(rows)
        episodes.append(episode)
        print(f"Episode {seed}: {len(clip.rgb)} RGB-D frames, {time.perf_counter() - start:.1f} s", flush=True)
    summary = {
        "model": models.metadata(), "camera": CAMERA, "control_hz": 20,
        "gap_frames": GAP_FRAMES, "demo_episode": demo, "episodes": episodes,
        **aggregate(results),
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (args.output / "frames.jsonl").write_text(
        "".join(json.dumps(row, allow_nan=False) + "\n" for row in results), encoding="utf-8"
    )
    print(f"Saved {len(results)} frame results and summary to {args.output}", flush=True)


if __name__ == "__main__":
    main()
