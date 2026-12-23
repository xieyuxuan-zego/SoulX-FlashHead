# Resident Pro inference

Run from the repository root with the model directories described in the README,
FFmpeg on PATH, and OpenCV, NumPy, imageio-ffmpeg, PyTorch and Triton installed.
The optimized path targets RTX 4090 GPUs. The development environment used
PyTorch 2.6.0+cu124 and SageAttention 1.0.6. For two local GPUs it also used
xFuser 0.8.0 and yunchang 0.6.4. Use the matching versions for the compatibility
helpers. This entry point does not require vLLM or FP8.

Single GPU, with two independent requests in the same process

```bash
CUDA_VISIBLE_DEVICES=0 python generate_pro.py \
  --image examples/girl.png --audio examples/podcast_sichuan_16k.wav \
  --width 768 --height 1024 --requests 2 --output sample_results/pro.mp4
```

Two local GPUs for one video

```bash
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node=2 generate_pro.py \
  --image examples/girl.png --audio examples/podcast_sichuan_16k.wav \
  --output sample_results/pro_dual.mp4
```

Use --ckpt-dir and --wav2vec-dir to override the weight locations. Existing
outputs are protected. Request 2 adds _1 to the stem, request 3 adds _2.
Each request resets the audio history, seed and reference state. JSON timing
covers the generation loop through the CPU frame copy. Model load, image
preparation, restoration and video encoding are excluded. The first request
includes compilation. The driver buffers a request in RAM before encoding.

The full image is fit into the canvas with replicated edge padding. Both
dimensions must be multiples of 16. For a small face, supply
`--bbox X1 Y1 X2 Y2 --scale 1.25` in pixels on the fitted canvas. This
increases local sampling density and reverses the transform on every output
frame. Without a box, no warp is applied. Four steps are recommended.
The experimental --steps 2 and --steps 3 options may change lip shadows.

## Controls

- Single GPU defaults to FLASHHEAD_DIT_MODE=compile_blocks. Set it to off
  to compare eager execution. FLASHHEAD_DIT_COMPILE_THREADS defaults to 1.
- Two GPUs use Ulysses degree 2 and ring degree 1 with parallel VAE.
  The launcher disables block compilation. The process-local SageAttention
  adapter assumes ring degree 1 and cannot be used for multi-ring reduction.
- FLASHHEAD_AUDIO_SDPA=1 selects PyTorch SDPA for audio cross-attention
  while preserving the self-attention backend. Compare mouth shape and
  color on your own inputs. PyTorch chooses the available SDPA kernel.
- The original generate_video.py supports PACED=1 for stream pacing
  and NREQ for repeated single-GPU requests. Its original full compilation
  and FP8 switches can be disabled with FLASHHEAD_PRO_OPT=1.

CPU checks

```bash
python -m unittest discover -s tests -p test_warp.py
python -m unittest discover -s tests -p test_generate_pro.py
```
