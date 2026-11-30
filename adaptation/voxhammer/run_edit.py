#!/usr/bin/env python
"""VoxHammer runner for Leonardo (ours; upstream files are not edited by this script).

It runs upstream `inference.py:run_complete_pipeline` (render -> DINOv2 features -> voxel mask -> edit)
exactly as the README command does, with these differences, all applied from outside:

  * weights come from local dirs (`--trellis_dir`), not the hub ids hard-coded in inference.py;
  * `torch.hub.load("facebookresearch/dinov2", ...)` (TRELLIS image cond model + extract_features) is
    redirected to the cached hub dir with source="local", so an offline compute node never calls GitHub;
  * SPARSE_ATTN_BACKEND defaults to xformers (no flash-attn in this env; edit_pipeline forces
    ATTN_BACKEND=sdpa for the dense attention, which the sparse modules do not accept);
  * the decoded TRELLIS Gaussians are also saved as `<output_dir>/output_gaussians.ply` and the raw decoded
    mesh as `<output_dir>/output_mesh_N.ply` (TRELLIS frame, before to_glb's simplification; both captured
    on the way into postprocessing_utils.to_glb);
  * `--cycles_device cuda` (default) enables the CUDA devices for Blender Cycles: upstream sets
    cycles.device = "GPU" but sets compute_device_type only after get_devices() and never enables a
    device, so Cycles may fall back to the CPU; `optix` uses OptiX; `upstream` keeps upstream code.
    The bpy 4.0.0 wheel has no sm_80 cubin: on an A100 the driver JIT-compiles kernel_compute_75.ptx
    once (cached in CUDA_CACHE_PATH, see adaptation/runtime_env.sh);
  * `<output_dir>/preview_gs.png`: 6 views of the edited Gaussians (TRELLIS renderer, white bg);
  * per-step wall time and torch peak GPU memory are printed and written to `<output_dir>/stats.json`;
  * `--is_text` is a real switch (upstream uses argparse type=bool: any non-empty string is True).

Run from anywhere (it chdirs to the repo root, which upstream needs for assets/preset/preset_grid64.ply):
  python adaptation/run_edit.py --output_dir ../output/voxhammer/example/smoke_image                         # image condition
  python adaptation/run_edit.py --output_dir ../output/voxhammer/example/smoke_text --is_text \
      --source_prompt "A boy." --target_prompt "A dog."                                  # text condition
"""
import argparse
import json
import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEIGHTS = os.environ.get("VH_WEIGHTS", "/leonardo_work/IscrC_EditGS/weights")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input_model", default="assets/example/model.glb")
    p.add_argument("--mask_glb", default="assets/example/mask.glb")
    p.add_argument("--output_dir", default="../output/voxhammer/example/smoke_image")
    p.add_argument("--render_dir", default=None, help="reuse an existing render dir (default <output_dir>/render)")
    p.add_argument("--image_dir", default="assets/example/images",
                   help="dir with 2d_render.png, 2d_mask.png, 2d_edit.png (image condition)")
    p.add_argument("--is_text", action="store_true", help="text-condition pipeline")
    p.add_argument("--source_prompt", default="")
    p.add_argument("--target_prompt", default="")
    p.add_argument("--trellis_dir", default=None,
                   help="local TRELLIS dir (default $VH_WEIGHTS/TRELLIS-{image,text}-large)")
    p.add_argument("--cycles_device", choices=["cuda", "optix", "upstream"], default="cuda")
    p.add_argument("--no_ply", action="store_true", help="do not save the decoded Gaussians as PLY")
    p.add_argument("--no_preview", action="store_true", help="do not render preview_gs.png")
    p.add_argument("--seed", type=int, default=None, help="torch seed (upstream sets none)")
    return p.parse_args()


def absp(p):
    return p if p is None or os.path.isabs(p) else os.path.abspath(p)


def patch_torch_hub():
    """Load facebookresearch/dinov2 from the local torch.hub cache (no GitHub request)."""
    import torch
    orig = torch.hub.load

    def hub_load(repo_or_dir, model, *args, **kwargs):
        if repo_or_dir.split(":")[0] == "facebookresearch/dinov2" and kwargs.get("source", "github") == "github":
            hub = torch.hub.get_dir()
            local = os.path.join(hub, "facebookresearch_dinov2_main")
            if not os.path.isfile(os.path.join(local, "hubconf.py")):
                raise FileNotFoundError(f"{local}/hubconf.py missing: pre-cache it on the login node (adaptation/env.sh)")
            for k in ("trust_repo", "force_reload", "skip_validation"):
                kwargs.pop(k, None)
            kwargs["source"] = "local"
            print(f"[run_edit] torch.hub.load({repo_or_dir!r}, {model!r}) -> local {local}", flush=True)
            return orig(local, model, *args, **kwargs)
        return orig(repo_or_dir, model, *args, **kwargs)

    torch.hub.load = hub_load


def patch_cycles_cuda(kind="CUDA"):
    """After upstream init_render_settings, really enable the CUDA/OptiX devices (upstream enables none)."""
    import bpy
    from voxhammer import bpy_render

    orig = bpy_render.BpyRenderer.init_render_settings

    def init_render_settings(self):
        orig(self)
        if self.engine != "CYCLES":
            return
        try:
            prefs = bpy.context.preferences.addons["cycles"].preferences
            prefs.compute_device_type = kind
            prefs.get_devices()
            used = []
            for d in prefs.devices:
                d.use = d.type == kind
                if d.use:
                    used.append(d.name)
            bpy.context.scene.cycles.device = "GPU" if used else "CPU"
            print(f"[run_edit] Cycles device: {bpy.context.scene.cycles.device} {used}", flush=True)
        except Exception as e:  # keep upstream settings
            print(f"[run_edit] Cycles CUDA setup failed ({e!r}); keeping upstream settings", flush=True)

    bpy_render.BpyRenderer.init_render_settings = init_render_settings


def patch_ply_export(ply_path, captured):
    """Keep (and save) the decoded Gaussians before upstream turns them into a GLB."""
    from trellis.utils import postprocessing_utils

    orig = postprocessing_utils.to_glb

    def to_glb(app_rep, mesh, *args, **kwargs):
        captured["gaussian"] = app_rep
        if ply_path is None:
            return orig(app_rep, mesh, *args, **kwargs)
        try:
            app_rep.save_ply(ply_path)
            print(f"[run_edit] Gaussians saved: {ply_path} ({app_rep.get_xyz.shape[0]} splats)", flush=True)
        except Exception as e:
            print(f"[run_edit] Gaussian PLY export failed: {e!r}", flush=True)
        mesh_path = os.path.join(os.path.dirname(ply_path), "output_mesh_N.ply")
        try:  # raw decoded mesh (TRELLIS frame N, before to_glb's simplification / Y-up rotation)
            import trimesh
            trimesh.Trimesh(vertices=mesh.vertices.detach().float().cpu().numpy(),
                            faces=mesh.faces.detach().cpu().numpy(), process=False).export(mesh_path)
            print(f"[run_edit] raw mesh saved: {mesh_path} ({mesh.faces.shape[0]} faces)", flush=True)
        except Exception as e:
            print(f"[run_edit] raw mesh export failed: {e!r}", flush=True)
        return orig(app_rep, mesh, *args, **kwargs)

    postprocessing_utils.to_glb = to_glb


def save_preview(gaussian, path, n=6, resolution=512):
    """n views around the object (yaw step 360/n, pitch 0.3 rad), TRELLIS Gaussian renderer, white bg."""
    try:
        import numpy as np
        import torch
        from PIL import Image
        from trellis.utils import render_utils
        yaws = [2 * np.pi * i / n for i in range(n)]
        extr, intr = render_utils.yaw_pitch_r_fov_to_extrinsics_intrinsics(yaws, [0.3] * n, 2, 40)
        with torch.no_grad():
            res = render_utils.render_frames(gaussian, extr, intr, {"resolution": resolution, "bg_color": (1, 1, 1)},
                                             verbose=False)
        Image.fromarray(np.concatenate(res["color"], axis=1)).save(path)
        print(f"[run_edit] preview -> {path}", flush=True)
    except Exception as e:
        print(f"[run_edit] preview failed: {e!r}", flush=True)


def main():
    args = parse_args()
    for k in ("input_model", "mask_glb", "output_dir", "render_dir", "image_dir", "trellis_dir"):
        setattr(args, k, absp(getattr(args, k)))
    os.chdir(REPO)
    sys.path.insert(0, REPO)
    os.environ.setdefault("SPARSE_ATTN_BACKEND", "xformers")
    os.makedirs(args.output_dir, exist_ok=True)
    render_dir = args.render_dir or os.path.join(args.output_dir, "render")
    trellis_dir = args.trellis_dir or os.path.join(
        WEIGHTS, "TRELLIS-text-large" if args.is_text else "TRELLIS-image-large")

    import torch
    patch_torch_hub()
    import inference  # upstream; its first import (voxhammer.edit_pipeline) sets ATTN_BACKEND=sdpa
    from trellis.pipelines import TrellisImageTo3DPipeline, TrellisTextTo3DPipeline
    if args.cycles_device != "upstream":
        patch_cycles_cuda(args.cycles_device.upper())
    captured = {}
    patch_ply_export(None if args.no_ply else os.path.join(args.output_dir, "output_gaussians.ply"), captured)

    stats = {"args": vars(args), "trellis_dir": trellis_dir, "steps": {},
             "env": {k: os.environ.get(k) for k in ("ATTN_BACKEND", "SPARSE_ATTN_BACKEND", "SPCONV_ALGO",
                                                     "HF_HUB_OFFLINE", "TORCH_HOME", "U2NET_HOME")}}

    def timed(name, fn):
        def wrapper(*a, **kw):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            out = fn(*a, **kw)
            torch.cuda.synchronize()
            stats["steps"][name] = {"wall_s": round(time.time() - t0, 1),
                                    "torch_peak_alloc_GiB": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                                    "torch_peak_reserved_GiB": round(torch.cuda.max_memory_reserved() / 2**30, 2)}
            print(f"[run_edit] {name}: {stats['steps'][name]}", flush=True)
            return out
        return wrapper

    for name in ("run_3d_rendering", "run_feature_extraction", "run_voxel_masking", "run_3d_editing"):
        setattr(inference, name, timed(name, getattr(inference, name)))

    if args.seed is not None:
        torch.manual_seed(args.seed)
    t0 = time.time()
    cls = TrellisTextTo3DPipeline if args.is_text else TrellisImageTo3DPipeline
    pipeline = cls.from_pretrained(trellis_dir)
    pipeline.cuda()
    stats["steps"]["load_pipeline"] = {"wall_s": round(time.time() - t0, 1)}
    print(f"[run_edit] pipeline {cls.__name__} from {trellis_dir} in {stats['steps']['load_pipeline']['wall_s']} s",
          flush=True)

    try:
        inference.run_complete_pipeline(
            pipeline=pipeline,
            input_model_path=args.input_model,
            mask_glb_path=args.mask_glb,
            render_dir=render_dir,
            output_path=os.path.join(args.output_dir, "output.glb"),
            image_dir=args.image_dir,
            is_text=args.is_text,
            source_prompt=args.source_prompt,
            target_prompt=args.target_prompt,
        )
        stats["ok"] = True
        if not args.no_preview and "gaussian" in captured:
            save_preview(captured["gaussian"], os.path.join(args.output_dir, "preview_gs.png"))
    finally:
        stats["total_wall_s"] = round(time.time() - t0, 1)
        with open(os.path.join(args.output_dir, "stats.json"), "w") as f:
            json.dump(stats, f, indent=2)
        print(f"[run_edit] stats -> {os.path.join(args.output_dir, 'stats.json')}", flush=True)


if __name__ == "__main__":
    main()
