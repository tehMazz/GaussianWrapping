#!/usr/bin/env python
"""Run upstream EditSplat (run_editing.py) on our scene, with our selection mechanisms patched in (ours).

The upstream file is imported, never edited; this script replaces only its __main__ block and monkeypatches:
  --raster k0|inria       k0 (default): kernel-0 rasterizer copy (es_common.setup_editsplat) for our GW scene
  --mfg_mask langsam|oracle|none
                          mask that keeps the source background in Multi-View Fusion Guidance (upstream: LangSAM on
                          --target_mask_prompt). oracle: our per-view bulldozer masks (--oracle_mask_dir/<view>.png),
                          LangSAM is not loaded. none: no LangSAM (use with --target_mask_prompt no_mask, global edit)
  --agt attn|gate|label|off
                          Attention-Guided Trimming weights per Gaussian (GaussianModel.apply_weights):
                          attn  = upstream (cross-attention of --object_prompt lifted to the Gaussians)
                          gate  = upstream attention x our label_1 (edit, prune and densify only bulldozer Gaussians)
                          label = our label_1 as a binary mask, no attention trimming (k_percent -> 0)
                          off   = all ones, no trimming (k_percent -> 0): whole-scene edit
  --labels labels.npy     per-Gaussian labels in checkpoint order (prepare_kitchen.py), for gate / label
  --max_views N           use N training views (evenly spaced by name) instead of all, for smoke tests
  --save_targets_every K  save every K-th initial IP2P edit and MFG target (512x512) to <out>/targets/
  --upstream_render       also run upstream render_sets() at the end (all train + test views into -m)
  --out                   our flat output dir; -m (upstream model dir) defaults to <out>/model
Everything else goes to upstream's parser (ModelParams / OptimizationParams / PipelineParams / EditingParams).
Writes <out>/edited.ply (the final upstream point_cloud.ply) and <out>/run_stats.json (stage times, peak memory).
"""
import argparse
import functools
import glob
import json
import os
import resource
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from es_common import IMAGEREWARD_DIR, load_mask, setup_editsplat  # noqa: E402

T_START = time.time()
STATE = dict(stages={}, counts={}, calls={"edit_image": 0, "edit_image_MFG": 0, "mask": 0})


def stage(name):
    if name not in STATE["stages"]:
        STATE["stages"][name] = round(time.time() - T_START, 2)
        print(f"[run_bea] stage {name} at {STATE['stages'][name]} s", flush=True)


def parse_ours(argv):
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--out", required=True)
    ap.add_argument("--raster", choices=["k0", "inria"], default="k0")
    ap.add_argument("--mfg_mask", choices=["langsam", "oracle", "none"], default="langsam")
    ap.add_argument("--oracle_mask_dir", default=None)
    ap.add_argument("--agt", choices=["attn", "gate", "label", "off"], default="attn")
    ap.add_argument("--labels", default=None)
    ap.add_argument("--label_id", type=int, default=1)
    ap.add_argument("--max_views", type=int, default=0)
    ap.add_argument("--save_targets_every", type=int, default=20)
    ap.add_argument("--upstream_render", action="store_true")
    ap.add_argument("--imagereward_dir", default=IMAGEREWARD_DIR)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry_run", action="store_true",
                    help="parse + patch + tokenizer check, then exit before loading any model (login-node check)")
    return ap.parse_known_args(argv)


def check_object_prompt(tokenizer, edp, args, ours):
    """Upstream picks the attention map of the last token containing object_prompt and crashes when none does."""
    toks = tokenizer.convert_ids_to_tokens(tokenizer(edp.target_prompt).input_ids)
    if not any(edp.object_prompt in t for t in toks):
        if ours.agt in ("label", "off"):
            print(f"[run_bea] object_prompt '{edp.object_prompt}' not a token of {toks}; unused by --agt {ours.agt}, "
                  f"set to '' (upstream would crash on a None attention map)")
            args.object_prompt = edp.object_prompt = ""
        else:
            sys.exit(f"object_prompt '{edp.object_prompt}' matches no token of the target prompt: {toks}")
    print(f"[run_bea] tokens {toks}; object_prompt '{edp.object_prompt}' "
          f"-> {[t for t in toks if edp.object_prompt in t][-1:]} (last match is used upstream)")


def main():
    ours, rest = parse_ours(sys.argv[1:])
    if ours.agt in ("gate", "label") and not ours.labels:
        sys.exit("--agt gate/label needs --labels")
    if ours.mfg_mask == "oracle" and not ours.oracle_mask_dir:
        sys.exit("--mfg_mask oracle needs --oracle_mask_dir")
    os.makedirs(ours.out, exist_ok=True)
    if "-m" not in rest and "--model_path" not in rest:
        rest += ["-m", os.path.join(ours.out, "model")]

    setup_editsplat(ours.raster)
    import numpy as np
    import torch
    from PIL import Image
    import ImageReward
    import run_editing as RE  # upstream (imports lang_sam, ImageReward, diffusers, scene, ...)
    from scene.gaussian_model import GaussianModel
    from scene import Scene

    stage("imports")
    # ---------------------------------------------------------------- upstream __main__ argument parsing
    parser = argparse.ArgumentParser(description="EditSplat via adaptation/run_bea.py")
    lp, op, pp, ed = RE.ModelParams(parser), RE.OptimizationParams(parser), RE.PipelineParams(parser), \
        RE.EditingParams(parser)
    args = parser.parse_args(rest)
    dataset, opt, pipe, edp = lp.extract(args), op.extract(args), pp.extract(args), ed.extract(args)
    assert not dataset.view_shuffling, "oracle masks / target dumps assume view_shuffling False (upstream default)"
    if ours.agt in ("label", "off") and opt.k_percent != 0:
        print(f"[run_bea] --agt {ours.agt}: k_percent {opt.k_percent} -> 0 (no attention trimming)")
        opt.k_percent = 0.0
    RE.set_seed(ours.seed)

    # ---------------------------------------------------------------- patches
    ckpt_abs = os.path.abspath(dataset.source_checkpoint) if dataset.source_checkpoint else None
    _torch_load = torch.load

    def torch_load(f, *a, **k):  # our checkpoint may hold CPU tensors (prepared on the login node)
        if ckpt_abs and isinstance(f, (str, os.PathLike)) and os.path.abspath(f) == ckpt_abs:
            k.setdefault("map_location", "cuda")
            stage("load_checkpoint")
        return _torch_load(f, *a, **k)
    torch.load = torch_load

    # ImageReward: weights pre-downloaded to --imagereward_dir (upstream default ~/.cache/ImageReward, home quota)
    ImageReward.load = functools.partial(ImageReward.load, download_root=ours.imagereward_dir)

    class Dataset(RE.CameraDataset):
        def __init__(self, scene):
            super().__init__(scene)
            n_all = len(self.camera_list)
            if ours.max_views and ours.max_views < n_all:
                names = sorted(c.image_name for c in self.camera_list)
                keep = {names[i] for i in np.linspace(0, n_all - 1, ours.max_views).round().astype(int)}
                self.camera_list = [c for c in self.camera_list if c.image_name in keep]  # upstream order kept
            STATE["dataset"] = self
            STATE["counts"].update(train_views_all=n_all, train_views_used=len(self.camera_list))
            print(f"[run_bea] training views: {len(self.camera_list)} / {n_all}")
    RE.CameraDataset = Dataset

    class StubSAM:
        """Replaces LangSAM: oracle -> our mask of the k-th MFG view (dataloader order); none -> no detection."""
        def predict(self, image_pil, text_prompt, *a, **k):
            i = STATE["calls"]["mask"]
            STATE["calls"]["mask"] += 1
            if ours.mfg_mask == "none":
                return torch.tensor([]), [], [], []
            cam = STATE["dataset"].camera_list[i]
            m = load_mask(ours.oracle_mask_dir, cam.image_name, image_pil.size)
            if i % max(ours.save_targets_every, 1) == 0:
                os.makedirs(os.path.join(ours.out, "targets/mask"), exist_ok=True)
                Image.fromarray((m * 255).astype(np.uint8)).save(os.path.join(ours.out, "targets/mask", f"{cam.image_name}.png"))
            return torch.from_numpy(m)[None].float(), [], [], []
    if ours.mfg_mask in ("oracle", "none"):
        RE.LangSAM = StubSAM

    gate = {}

    def gate_tensor(n, device):
        if "t" not in gate:
            if ours.agt == "off":
                gate["t"] = torch.ones((n, 1), device=device)
            else:
                lab = np.load(ours.labels)
                assert lab.shape[0] == n, f"labels {lab.shape[0]} != Gaussians {n}"
                gate["t"] = torch.from_numpy((lab == ours.label_id).astype(np.float32))[:, None].to(device)
                STATE["counts"]["gate_gaussians"] = int((lab == ours.label_id).sum())
        return gate["t"]

    _apply_weights = GaussianModel.apply_weights

    def apply_weights(self, camera, weights, weights_cnt, image_weights):
        stage("agt")
        STATE["counts"].setdefault("gaussians_before", int(weights.shape[0]))
        if ours.agt == "attn":
            return _apply_weights(self, camera, weights, weights_cnt, image_weights)
        g = gate_tensor(weights.shape[0], weights.device)
        if ours.agt == "gate":
            _apply_weights(self, camera, weights, weights_cnt, image_weights)
            weights.mul_(g)
        else:  # label / off: binary per-Gaussian mask, independent of the attention maps
            weights.copy_(g)
            weights_cnt.fill_(1)
    GaussianModel.apply_weights = apply_weights

    _densify = GaussianModel.densify_and_prune

    def densify_and_prune(self, *a, **k):
        first = k.get("is_first_densification", False)
        if first:
            stage("optimize")
            nz = int((self.mask > 0).sum())
            STATE["counts"]["agt_mask_nonzero"] = nz
            n0 = self._xyz.shape[0]
            # upstream trims the top int(k_percent% x ALL Gaussians) of the mask; with label gating, a k larger than the
            # number of nonzero (bulldozer) weights would also prune zero-weight background Gaussians -> cap k at nz
            kp = k.get("k_percent", 0.15)
            if ours.agt == "gate" and int((kp / 100) * self.mask.numel()) > nz:
                k["k_percent"] = 100.0 * nz / self.mask.numel()
                STATE["counts"]["k_percent_capped"] = k["k_percent"]
                print(f"[run_bea] WARNING: only {nz} gated Gaussians have AGT weight > 0; k_percent {kp} -> "
                      f"{k['k_percent']:.5f} so no background Gaussian is trimmed", flush=True)
            if nz == 0:
                print("[run_bea] WARNING: AGT mask is all zero: no Gaussian is editable", flush=True)
        out = _densify(self, *a, **k)
        if first:
            STATE["counts"]["trimmed_first_densification"] = n0 - int(self._xyz.shape[0])
            STATE["counts"]["editable_after_trim"] = int(self.mask.sum())
        return out
    GaussianModel.densify_and_prune = densify_and_prune

    _save = Scene.save

    def scene_save(self, iteration):
        stage("save")
        STATE["counts"]["gaussians_after"] = int(self.gaussians._xyz.shape[0])
        STATE["final_iteration"] = int(iteration)
        return _save(self, iteration)
    Scene.save = scene_save

    if not ours.upstream_render:
        RE.render_sets = lambda *a, **k: print("[run_bea] upstream render_sets skipped (use --upstream_render)")

    if ours.dry_run:
        from transformers import CLIPTokenizer
        check_object_prompt(CLIPTokenizer.from_pretrained("timbrooks/instruct-pix2pix", subfolder="tokenizer"), edp, args, ours)
        print(f"[run_bea] dry run ok: model_path={args.model_path} source={dataset.source_path} images={dataset.images} "
              f"resolution={dataset.resolution} data_device={dataset.data_device} eval={dataset.eval} "
              f"checkpoint={dataset.source_checkpoint} epoch={opt.epoch} k_percent={opt.k_percent} "
              f"attn_thres={opt.attn_thres} prompts={vars(edp)} ours={vars(ours)}")
        print(f"[run_bea] patched: LangSAM={RE.LangSAM.__name__} CameraDataset={RE.CameraDataset.__name__} "
              f"apply_weights={GaussianModel.apply_weights.__name__} render_sets={getattr(RE.render_sets, '__name__', '?')}")
        return

    # ---------------------------------------------------------------- pipeline (upstream __main__)
    device = RE.device
    pipeline = RE.editsplat_Pipeline.from_pretrained("timbrooks/instruct-pix2pix", torch_dtype=torch.bfloat16).to(device)
    stage("ip2p_loaded")
    check_object_prompt(pipeline.tokenizer, edp, args, ours)

    def wrap_edit(fn_name, sub):
        fn = getattr(pipeline, fn_name)

        @functools.wraps(fn)
        def wrapped(*a, **k):
            stage(sub)
            i = STATE["calls"][fn_name]
            STATE["calls"][fn_name] += 1
            img = fn(*a, **k)
            if ours.save_targets_every > 0 and i % ours.save_targets_every == 0:
                name = STATE["dataset"].camera_list[i].image_name
                d = os.path.join(ours.out, "targets", sub)
                os.makedirs(d, exist_ok=True)
                arr = (img[0].detach().float().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
                Image.fromarray(arr).save(os.path.join(d, f"{name}.png"))
            return img
        setattr(pipeline, fn_name, wrapped)
    wrap_edit("edit_image", "initial")
    wrap_edit("edit_image_MFG", "mfg")

    os.makedirs(args.model_path, exist_ok=True)
    with open(os.path.join(args.model_path, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)
    shutil.copyfile(RE.__file__, os.path.join(args.model_path, "train_frozen.py"))
    json.dump(dict(ours=vars(ours), upstream=vars(args), argv=sys.argv), open(os.path.join(ours.out, "run_args.json"), "w"),
              indent=1)

    torch.cuda.reset_peak_memory_stats()
    pipeline(dataset=dataset, opt=opt, pipe=pipe, ed=edp)
    stage("done")
    print("\nEditing complete.")

    # ---------------------------------------------------------------- outputs
    it = STATE.get("final_iteration")
    ply = os.path.join(args.model_path, "point_cloud", f"iteration_{it}", "point_cloud.ply")
    if not os.path.exists(ply):
        ply = sorted(glob.glob(os.path.join(args.model_path, "point_cloud", "iteration_*", "point_cloud.ply")),
                     key=lambda p: int(p.split("iteration_")[-1].split("/")[0]))[-1]
    dst = os.path.join(ours.out, "edited.ply")
    if os.path.lexists(dst):
        os.remove(dst)
    os.symlink(os.path.relpath(ply, ours.out), dst)
    st = STATE["stages"]
    order = ["imports", "ip2p_loaded", "load_checkpoint", "initial", "mfg", "agt", "optimize", "save", "done"]
    durations = {f"{a}->{b}": round(st[b] - st[a], 1) for a, b in zip(order, order[1:]) if a in st and b in st}
    stats = dict(
        wall_s=round(time.time() - T_START, 1), stages_at_s=st, stage_durations_s=durations,
        peak_vram_allocated_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2),
        peak_vram_reserved_gib=round(torch.cuda.max_memory_reserved() / 2**30, 2),
        peak_rss_gib=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2),
        counts=STATE["counts"], calls=STATE["calls"], final_iteration=it, edited_ply=ply,
        epochs=opt.epoch, k_percent=opt.k_percent, attn_thres=opt.attn_thres,
        mode=dict(raster=ours.raster, mfg_mask=ours.mfg_mask, agt=ours.agt, max_views=ours.max_views),
        prompts=dict(target=edp.target_prompt, object=edp.object_prompt, target_mask=edp.target_mask_prompt,
                     sampling=edp.sampling_prompt),
        gpu=torch.cuda.get_device_name(0))
    json.dump(stats, open(os.path.join(ours.out, "run_stats.json"), "w"), indent=1)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
