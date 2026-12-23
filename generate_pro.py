"""Resident Pro generation on one GPU or two local torchrun workers."""

import argparse
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ckpt-dir", default="models/SoulX-FlashHead-1_3B")
    parser.add_argument("--wav2vec-dir", default="models/wav2vec2-base-960h")
    parser.add_argument("--width", type=int, default=768)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--bbox", type=float, nargs=4, metavar=("X1", "Y1", "X2", "Y2"),
                        help="Face rectangle in output canvas pixels, enabling reversible warping")
    parser.add_argument("--scale", type=float, default=1.25)
    parser.add_argument("--steps", type=int, choices=(2, 3, 4), default=4)
    parser.add_argument("--requests", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if args.requests < 1 or args.output.suffix.lower() != ".mp4":
        parser.error("Use a positive request count and an MP4 output")
    if any(d <= 0 or d % 16 for d in (args.width, args.height)):
        parser.error("Pro requires positive multiples of 16 for both dimensions")
    return args


def prepare_image(args, folder):
    """Fit the entire image inside the canvas and optionally warp the face."""
    image = cv2.imread(str(args.image))
    if image is None:
        raise ValueError(f"Cannot read {args.image}")
    h, w = image.shape[:2]
    ratio = min(args.width / w, args.height / h)
    width, height = max(1, round(w * ratio)), max(1, round(h * ratio))
    image = cv2.resize(image, (width, height), interpolation=cv2.INTER_LANCZOS4)
    dx, dy = args.width - width, args.height - height
    image = cv2.copyMakeBorder(image, dy // 2, dy - dy // 2, dx // 2, dx - dx // 2,
                               cv2.BORDER_REPLICATE)
    restore = None
    if args.bbox:
        from flash_head.warp import build_maps

        x, y, rx, ry = build_maps(args.width, args.height, args.bbox, args.scale)
        image = cv2.remap(image, x, y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        restore = rx, ry
    path = Path(folder) / "condition.png"
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Cannot write {path}")
    return str(path), restore


def audio_windows(audio, chunk_size, cache_size):
    """Start every request with silent history and pad only the last chunk."""
    if not len(audio) or not 0 < chunk_size <= cache_size:
        raise ValueError("Invalid audio or streaming window")
    history = np.zeros(cache_size, dtype=audio.dtype)
    padded = np.pad(audio, (0, -len(audio) % chunk_size))
    for chunk in padded.reshape(-1, chunk_size):
        history = np.concatenate((history[chunk_size:], chunk))
        yield history


def encode(chunks, restore, frame_count, fps, audio, output, folder):
    import imageio.v2 as imageio

    tmp = Path(folder) / "silent.mp4"
    remaining = frame_count
    with imageio.get_writer(str(tmp), fps=fps, codec="h264", ffmpeg_params=["-bf", "0"]) as writer:
        for chunk in chunks:
            for rgb in chunk[:remaining].numpy().astype(np.uint8):
                if restore is not None:
                    rgb = cv2.remap(rgb, *restore, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                writer.append_data(rgb)
                remaining -= 1
    if remaining:
        raise RuntimeError("Generated fewer video frames than expected")
    output.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-v", "error", "-n", "-i", str(tmp), "-i", str(audio),
                    "-map", "0:v", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac",
                    "-t", str(frame_count / fps), str(output)], check=True)


def generate(args, world, folder):
    import librosa
    import torch
    import torch.distributed as dist
    from flash_head import inference

    rank = int(os.environ.get("RANK", "0"))
    condition, restore = prepare_image(args, folder)
    pipeline = inference.get_pipeline(world, args.ckpt_dir, "pro", args.wav2vec_dir)
    inference.infer_params.update(width=args.width, height=args.height, sample_steps=args.steps)
    config = inference.get_infer_params()
    rate, fps = config["sample_rate"], config["tgt_fps"]
    history = config["motion_frames_num"]
    step = (config["frame_num"] - history) * rate // fps
    end = config["cached_audio_duration"] * fps
    audio, _ = librosa.load(str(args.audio), sr=rate, mono=True)
    count = (len(audio) * fps + rate - 1) // rate
    if not count:
        raise ValueError("Audio is empty")
    for request in range(args.requests):
        output = args.output
        if request:
            output = output.with_name(f"{output.stem}_{request}.mp4")
        if output.exists():
            raise FileExistsError(output)
        # Rebuild the reference latent, motion history and seeded generator.
        inference.get_base_data(pipeline, condition, args.seed, False)
        optimizer = getattr(pipeline.model, "_dit_optimizer", None)
        if optimizer is not None and hasattr(optimizer, "reset_request_stats"):
            optimizer.reset_request_stats()
        batches = []
        torch.cuda.synchronize()
        if world == 2:
            dist.barrier()
        start = time.perf_counter()
        for window in audio_windows(audio, step, config["cached_audio_duration"] * rate):
            embedding = inference.get_audio_embedding(pipeline, window, end - config["frame_num"], end)
            frames = inference.run_pipeline(pipeline, embedding)[history:].cpu()
            pipeline.finalize_stage_timing()
            if rank == 0:
                batches.append(frames)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        if world == 2:
            duration = torch.tensor(elapsed, device=pipeline.device)
            dist.all_reduce(duration, op=dist.ReduceOp.MAX)
            elapsed = duration.item()
        if rank == 0:
            encode(batches, restore, count, fps, args.audio, output, folder)
            result = dict(request=request, output=str(output), frames=count,
                          generation_seconds=elapsed, generation_fps=count / elapsed)
            if optimizer is not None and hasattr(optimizer, "summary"):
                summary = optimizer.summary()
                result.update({
                    "self_attn_mode": summary.get("self_attn_mode"),
                    "sol_tau": summary.get("sol_tau"),
                    "sol_guard": summary.get("sol_guard"),
                    "dense_self_attn_calls": summary.get("dense_self_attn_calls"),
                    "sparse_self_attn_calls": summary.get("sparse_self_attn_calls"),
                    "self_attn_fallback_calls": summary.get("self_attn_fallback_calls"),
                    "forward_calls": summary.get("forward_calls"),
                    "compiled_block_shared": summary.get("compiled_block_shared"),
                })
            print(json.dumps(result))
        if world == 2:
            dist.barrier()


def configure_env():
    """Apply default Pro speeds for both single and dual GPU runs."""
    os.environ["FLASHHEAD_PRO_OPT"] = "1"
    os.environ.setdefault("FLASHHEAD_LOSSY_ACCEL", "1")
    os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")
    os.environ.setdefault("FLASHHEAD_DIT_COMPILE_THREADS", "1")
    os.environ.setdefault("FLASHHEAD_DIT_MODE", "compile_blocks")
    os.environ.setdefault("FLASHHEAD_DIT_EVENTS", "1")
    os.environ.setdefault("FLASHHEAD_SELF_ATTN_MODE", "sol_triton")
    os.environ.setdefault("FLASHHEAD_SOL_TAU", "1.0")
    os.environ.setdefault("FLASHHEAD_SOL_GUARD", "step0only")


def main():
    args = parse_args()
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world not in (1, 2):
        raise ValueError("Use one GPU or two local torchrun workers")
    configure_env()

    import torch
    import torch.distributed as dist

    if world == 2:
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        from flash_head.xfuser_compat import apply, patch_ring_sage_attention

        apply()
        patch_ring_sage_attention()
    try:
        with tempfile.TemporaryDirectory() as folder:
            generate(args, world, folder)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
