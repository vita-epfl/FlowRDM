"""Text-to-video with the inference code released with Wan2.2 (TI2V-5B), for a file of prompts.

The call of the release's ``generate.py`` for ``--task ti2v-5B`` without an image: ``WanTI2V(config=ti2v_5B,
...).generate(...)`` with the config's defaults (1280 x 704, 121 frames, UniPC with 50 steps, shift 5, guidance 5, the
config's negative prompt, weights converted to bf16), saved with the release's ``save_video`` at 24 fps. The model is
loaded once per process and ``wan/__init__.py`` is not executed (it imports the tasks that this script does not use);
the submodules are imported from the same files. Where the flash-attn package of the release's requirements is not
installed, its attention call is computed by torch (``sdpa_attention.py``).

    python generate_released.py --wan22 <checkout of Wan2.2> --checkpoint <Wan2.2-TI2V-5B> --prompts prompts.jsonl \
        --out <dir> --seeds 0 1 [--weights released_names.safetensors] [--shard I --shards N]

``prompts.jsonl``: ``{"id", "prompt"}`` per line (the extended evaluation prompts). ``--weights``: a state dict under
the release's parameter names (``export_weights.py``), loaded over the released transformer. Output:
``<out>/<id>_s<seed>.mp4``; existing files are skipped. The first row of the paper's preference table uses the seeds 0
and 1 for the base model and for the post-trained model.
"""

import argparse
import json
import os
import sys
import time
import types


def released(wan22):
    """The ``wan`` package of the release without running ``wan/__init__.py``."""
    import sdpa_attention

    if sdpa_attention.install():
        print("[generate] flash-attn is not installed: attention through torch scaled_dot_product_attention", flush=True)
    package = types.ModuleType("wan")
    package.__path__ = [f"{wan22}/wan"]
    sys.modules["wan"] = package
    from wan.configs import MAX_AREA_CONFIGS, SIZE_CONFIGS, WAN_CONFIGS
    from wan.textimage2video import WanTI2V
    from wan.utils.utils import save_video

    return WAN_CONFIGS["ti2v-5B"], SIZE_CONFIGS, MAX_AREA_CONFIGS, WanTI2V, save_video


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--wan22", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--prompts", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--weights", default="")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()

    config, sizes, areas, WanTI2V, save_video = released(args.wan22)
    size = "1280*704"
    rows = [json.loads(line) for line in open(args.prompts) if line.strip()]
    jobs = [(row, seed) for row in rows for seed in args.seeds][args.shard::args.shards]
    os.makedirs(args.out, exist_ok=True)
    todo = [(row, seed) for row, seed in jobs if not os.path.exists(f"{args.out}/{row['id']}_s{seed}.mp4")]
    print(f"[generate] shard {args.shard}/{args.shards}: {len(todo)} of {len(jobs)} to do; {size} x {config.frame_num} frames, "
          f"unipc {config.sample_steps} steps, shift {config.sample_shift}, guidance {config.sample_guide_scale}", flush=True)
    if not todo:
        return
    pipe = WanTI2V(config=config, checkpoint_dir=args.checkpoint, device_id=args.device, rank=0, t5_fsdp=False,
                   dit_fsdp=False, use_sp=False, t5_cpu=False, convert_model_dtype=True)
    if args.weights:
        from safetensors.torch import load_file

        state = load_file(args.weights)
        missing, unexpected = pipe.model.load_state_dict(state, strict=False)
        assert not unexpected, unexpected[:5]
        print(f"[generate] {len(state)} tensors from {args.weights}; {len(missing)} keys keep the released values", flush=True)
    for row, seed in todo:
        start = time.time()
        video = pipe.generate(row["prompt"], img=None, size=sizes[size], max_area=areas[size], frame_num=config.frame_num,
                              shift=config.sample_shift, sample_solver="unipc", sampling_steps=config.sample_steps,
                              guide_scale=config.sample_guide_scale, seed=seed, offload_model=False)
        name = f"{row['id']}_s{seed}"
        temporary = f"{args.out}/.{name}.part.mp4"
        save_video(tensor=video[None], save_file=temporary, fps=config.sample_fps, nrow=1, normalize=True, value_range=(-1, 1))
        os.replace(temporary, f"{args.out}/{name}.mp4")
        print(f"[generate] {name}: {tuple(video.shape)} in {time.time() - start:.0f} s", flush=True)
        del video


if __name__ == "__main__":
    main()
