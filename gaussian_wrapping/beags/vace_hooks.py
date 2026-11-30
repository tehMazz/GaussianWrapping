"""Training-free hooks inside the Wan2.1-VACE sampler for VSE v2 (docs/vse/vse_v2_plan.md section 5: V1 x0-pin, V1dn
DATENeRF release, V2 group masks, V5 layout start), plus the latent bookkeeping they need.

Pure torch (+ beags.vse_masks, itself pure torch): no diffusers import at module level, so the GW env runs every CPU
test but the ones that build the real scheduler. The hooks patch INSTANCE attributes of a loaded pipe / scheduler and
return an undo callable; the caller installs them right before pipe(...) and undoes them in `finally`.

    cells = pin_cells(masks, n_ref=1, erode=1)                 # (1, 1, n_ref + L, H/8, W/8) bool, ref slots False
    z = encode_norm(pipe, rgb_frames, H, W)                    # (1, 16, L, H/8, W/8), normalised as the pipeline does
    undo = install_x0_pin(pipe.scheduler, z, cells, release_sigma=0.0)
    try: out = pipe(...)
    finally: undo()

Latent layout (diffusers 0.39.0 pipeline_wan_vace.py, qwenedit env; P:<line> below):
  - F = 4m + 1 pixel frames -> L = (F - 1) / 4 + 1 latent frames: latent 0 = frame 0 alone, latent k = frames
    4k-3..4k (causal Wan VAE); one latent cell = 8 x 8 pixels;
  - every reference image is ONE latent frame PREPENDED to the video latents: in the noisy sample (__call__ asks
    prepare_latents for num_frames + 4 n_ref frames, P:931-941), in the conditioning (prepare_video_latents P:568-578)
    and in the mask channel (prepare_masks pads zeros, P:626-629). The scheduler therefore sees (1, 16, n_ref + L, h, w)
    and the decoder drops the first n_ref frames (P:1022). Reference slots are never pinned here;
  - normalisation: z_norm = (z - latents_mean) / latents_std with vae.config's values. The pipeline's own variable
    called latents_std holds 1 / std and MULTIPLIES (P:547-556); the decode divides by it (P:1026-1034). encode_norm /
    decode_norm copy those expressions literally, so the round trip matches the pipeline bit for bit.

x0-pin (V1): UniPC (flow_prediction, predict_x0) turns the model output into a clean-sample guess x0 =
sample - sigma * v in convert_model_output; the predictor, the corrector and the multistep history all read that x0.
Overwriting it with z on pinned cells keeps those cells EXACTLY on the path (1 - sigma) z + sigma eps (eps implied
by the initial sample) and ends them at z (tests/test_vace_hooks.py: real Wan scheduler config, 30 steps). A
release sigma r > 0 (V1dn, DATENeRF's hybrid schedule) applies the override only while the step's sigma > r; after
that the model's own x0 is used and the corrector blends smoothly (a latent blend in callback_on_step_end would jump
by up to ~1.15 latent std at the release, docs/vse/vse_v2_plan.md V1). The first released step restarts UniPC's
multistep warm-up (lower_order_nums = 0: a first-order predictor on that one step, on all cells), because the history
still holds z there and the order-2 predictor would extrapolate the z -> model-x0 jump (~1.5x pull on the pinned
cells). Euler (FlowMatchEulerDiscreteScheduler, the
fallback) has no convert_model_output: the hook replaces the velocity on pinned cells by (sample - z) / sigma, the
velocity whose x0 is z.

Sigmas: the release compares sigma rounded to 3 decimals (the precision the plan quotes the schedule in) with r;
the layout start takes the step whose sigma is NEAREST to the requested one. 30 UniPC steps with shift 3 have sigma
0.93757 / 0.92317 / 0.908 at steps 5-7 and 0.77452 at step 14, so "0.923" and the plan's shorthand "0.92" both start
at step 6 (24 steps), and "0.775" releases at step 14 (pinned for steps 0-13).
"""
import copy

import torch
import torch.nn.functional as F

from beags import vse_masks as vm

SIGMA_DECIMALS = 3


def sigma_q(sigma):
    """Sigma at the plan's 3-decimal precision (module docstring)."""
    return round(float(sigma), SIGMA_DECIMALS)


# ====================================================================== latent bookkeeping
def latent_frames(num_frames, temporal=4):
    """Latent frames of a num_frames video (prepare_latents: (F - 1) // 4 + 1); refuses F != 4m + 1."""
    if (int(num_frames) - 1) % temporal:
        raise ValueError(f"{num_frames} frames: VACE needs {temporal}k + 1")
    return (int(num_frames) - 1) // temporal + 1


def latent_shape(num_frames, height, width, n_ref=0, channels=16, temporal=4, spatial=8):
    """Shape of the noisy sample the pipeline draws (prepare_latents with num_frames + 4 n_ref frames):
    81 frames, 512 x 768, one reference -> (1, 16, 22, 64, 96)."""
    return (1, int(channels), latent_frames(int(num_frames) + temporal * int(n_ref), temporal),
            int(height) // spatial, int(width) // spatial)


def frame_latent(frame, temporal=4):
    """Latent index (without reference slots) that pixel frame `frame` belongs to: 0 -> 0, 1-4 -> 1, 5-8 -> 2..."""
    return 0 if frame == 0 else (int(frame) + temporal - 1) // temporal


def _bool_stack(x, name):
    """(T, H, W) bool from a tensor / ndarray / list of PIL L images; uint8-like values are on 0-255."""
    if isinstance(x, (list, tuple)):
        import numpy as np
        x = torch.from_numpy(np.stack([np.asarray(m) for m in x]))
    x = torch.as_tensor(x)
    if x.dim() != 3:
        raise ValueError(f"{name}: expected (T, H, W), got {tuple(x.shape)}")
    return x


def keep_from_masks(masks):
    """Request masks (255 = generate, or bool True = generate) -> (T, H, W) bool keep (mask < 128)."""
    m = _bool_stack(masks, "masks")
    return ~m if m.dtype == torch.bool else (m.to(torch.int32) < 128)


def pin_cells(masks, n_ref, erode=1, mode="mask", cls=None, temporal=4, spatial=8):
    """Latent cells to pin (V1): a cell is pinned when ALL its spatial x spatial pixels in ALL frames of its latent
    group are keep (mode "mask": request mask < 128; mode "group": cls == K, V2), then the pinned set is eroded by
    `erode` cells (square, the image border is not an edge: vse_masks.erode) so the 8-px blocks next to generated
    content stay free. Latent 0 = frame 0 alone (the key, all keep: pinned); reference slots are never pinned.
    masks / cls: (T, H, W) tensors, arrays or lists of PIL images, T = 4m + 1, H and W multiples of spatial.
    Returns (1, 1, n_ref + L, H / spatial, W / spatial) bool."""
    if mode == "mask":
        keep = keep_from_masks(masks)
    elif mode == "group":
        if cls is None:
            raise ValueError("pin_cells mode 'group' needs cls")
        keep = _bool_stack(cls, "cls").to(torch.int64) == vm.K_CLS
    else:
        raise ValueError(f"pin_cells mode {mode!r}: mask | group")
    T, H, W = keep.shape
    if H % spatial or W % spatial:
        raise ValueError(f"{W}x{H}: not a multiple of the {spatial}-px latent cell")
    groups = vm.latent_groups(T, temporal)
    lat = torch.stack([keep[g].all(0) for g in groups])                    # (L, H, W): keep in every group frame
    cell = ~(F.max_pool2d((~lat).float()[:, None], spatial, spatial)[:, 0] > 0.5)   # all pixels of the cell keep
    if erode > 0:
        cell = vm.erode(cell, int(erode))
    ref = torch.zeros((int(n_ref),) + tuple(cell.shape[1:]), dtype=torch.bool)
    return torch.cat([ref, cell.cpu()], 0)[None, None]


def cells_to_pixels(cells, n_ref, num_frames, temporal=4, spatial=8):
    """(1, 1, n_ref + L, h, w) cells -> (T, H, W) bool: pixel (f, y, x) lies in a pinned cell of frame f's latent."""
    c = cells.reshape(cells.shape[-3:])[int(n_ref):].bool()
    up = c.repeat_interleave(spatial, 1).repeat_interleave(spatial, 2)
    idx = torch.tensor([frame_latent(f, temporal) for f in range(int(num_frames))])
    return up[idx]


def cell_shares(cells, n_ref):
    """Pinned share per latent frame (reference slots left out)."""
    c = cells.reshape(cells.shape[-3:])[int(n_ref):].float()
    return [float(x) for x in c.mean((1, 2))]


def mask_channel_cells(masks, mask_mode="chain", temporal=4, spatial=8):
    """(T, H, W) masks (255 / True = generate) -> (L, h, w) bool: latent tokens whose VACE mask channel says generate
    in any of its spatial x spatial sub-pixels. chain = the stock prepare_masks (one nearest-exact frame per latent,
    vse_masks.latent_sample_frames: latent 0 reads frame 1), group = patch_group_masks (max over the own group)."""
    gen = ~keep_from_masks(masks)
    T = gen.shape[0]
    if mask_mode == "group":
        lat = torch.stack([gen[g].any(0) for g in vm.latent_groups(T, temporal)])
    else:
        lat = gen[vm.latent_sample_frames(T, temporal)]
    return F.max_pool2d(lat.float()[:, None], spatial, spatial)[:, 0] > 0.5


def pin_channel_conflict(cells, n_ref, masks, mask_mode="chain"):
    """Pinned cells whose mask-channel token says generate ("K enters twice and disagrees"): with chain masks the
    stock channel of latent 0 (the key, all keep, pinned) reads frame 1's mask, and a context window's last context
    latent reads the first arc frame's. Pixel-level pins never hit generate pixels; this is the 64-channel token VACE
    sees. Returns {"cells", "share", "per_latent" (share of each latent's pinned cells), "latents" (those > 0),
    "where" (per conflict latent: its group frames and the frames its channel reads)}."""
    c = cells.reshape(cells.shape[-3:])[int(n_ref):].bool()
    conf = c & mask_channel_cells(masks, mask_mode).to(c.device)
    per = [float(conf[k].sum()) / max(int(c[k].sum()), 1) for k in range(c.shape[0])]
    lats = [k for k, v in enumerate(per) if v > 0]
    T = int(_bool_stack(masks, "masks").shape[0])
    groups, samples = vm.latent_groups(T), vm.latent_sample_frames(T)
    where = [{"latent": k, "frames": [groups[k][0], groups[k][-1]],
              "channel_reads": [samples[k]] if mask_mode != "group" else [groups[k][0], groups[k][-1]]} for k in lats]
    return {"cells": int(conf.sum()), "share": float(conf.sum()) / max(int(c.sum()), 1), "per_latent": per,
            "latents": lats, "where": where}


# ====================================================================== latent encode / decode (P:547-578, 1026-1034)
def _device(pipe):
    dev = getattr(pipe, "_execution_device", None)
    if dev is None:
        dev = next(pipe.vae.parameters()).device
    return torch.device(dev)


def _vae_stats(vae, device):
    """(latents_mean, 1 / latents_std) as the pipeline builds them: float32, (1, z_dim, 1, 1, 1)."""
    zd = vae.config.z_dim
    mean = torch.tensor(vae.config.latents_mean, device=device, dtype=torch.float32).view(1, zd, 1, 1, 1)
    inv_std = 1.0 / torch.tensor(vae.config.latents_std, device=device, dtype=torch.float32).view(1, zd, 1, 1, 1)
    return mean, inv_std


@torch.no_grad()
def encode_norm(pipe, frames_pil, H, W):
    """Normalised VAE latents of a list of PIL frames, exactly as prepare_video_latents normalises the video
    (video_processor.preprocess_video -> vae.encode(...).latent_dist.mode() = retrieve_latents(sample_mode="argmax")
    -> (z - mean) * (1 / std) -> vae dtype). One frame = a reference image (preprocess_conditions puts an exact-size
    reference on its canvas unchanged). Returns (1, 16, L, H / 8, W / 8) on the pipe's execution device."""
    dev = _device(pipe)
    vae = pipe.vae
    v = pipe.video_processor.preprocess_video(list(frames_pil), int(H), int(W)).to(device=dev, dtype=vae.dtype)
    enc = vae.encode(v)
    z = enc.latent_dist.mode() if hasattr(enc, "latent_dist") else enc.latents
    mean, inv_std = _vae_stats(vae, z.device)
    return ((z.float() - mean) * inv_std).to(vae.dtype)


@torch.no_grad()
def decode_norm(pipe, z):
    """Normalised latents (1, 16, L, h, w) (no reference slots) -> list of PIL frames, as __call__'s decode
    (latents / (1 / std) + mean in the vae dtype, vae.decode, postprocess_video): the VAE-ceiling arm."""
    vae = pipe.vae
    lat = z.to(vae.dtype)
    zd = vae.config.z_dim
    mean = torch.tensor(vae.config.latents_mean).view(1, zd, 1, 1, 1).to(lat.device, lat.dtype)
    inv_std = 1.0 / torch.tensor(vae.config.latents_std).view(1, zd, 1, 1, 1).to(lat.device, lat.dtype)
    video = vae.decode(lat / inv_std + mean, return_dict=False)[0]
    return pipe.video_processor.postprocess_video(video, output_type="pil")[0]


def pipeline_noise(shape, seed, device):
    """The initial noise WanVACEPipeline draws for generator=torch.Generator().manual_seed(seed) (CPU generator, as
    vace_edit.run_pixels): randn_tensor in float32 on the CPU, moved to `device`. Nothing before prepare_latents
    consumes the generator (the VAE encodes use argmax), so an explicit-latent arm (V5) sees the same noise."""
    from diffusers.utils.torch_utils import randn_tensor
    return randn_tensor(tuple(shape), generator=torch.Generator().manual_seed(int(seed)), device=torch.device(device),
                        dtype=torch.float32)


# ====================================================================== instance patching
class Undo:
    """Callable that restores what a hook patched (idempotent); .log collects per-step records of the hook."""

    def __init__(self, fns, log=None):
        self._fns, self.log = list(fns), log if log is not None else []

    def __call__(self):
        while self._fns:
            self._fns.pop()()


def _patch(obj, name, fn):
    """Set obj.<name> = fn on the instance; returns the restore function (previous instance value or none)."""
    had = name in obj.__dict__
    old = obj.__dict__.get(name)
    setattr(obj, name, fn)

    def restore():
        if had:
            setattr(obj, name, old)
        else:
            obj.__dict__.pop(name, None)
    return restore


def _pad_front(z, T):
    """(1, C, L, h, w) -> (1, C, T, h, w) with T - L zero frames in front (the reference slots; never pinned)."""
    L = z.shape[2]
    if L > T:
        raise ValueError(f"x0-pin: z has {L} latent frames, the sample {T}")
    if L == T:
        return z
    return torch.cat([torch.zeros(z.shape[:2] + (T - L,) + z.shape[3:], dtype=z.dtype, device=z.device), z], 2)


# ====================================================================== V1 / V1dn: x0-pin
def install_x0_pin(sched, z, cells, release_sigma=0.0):
    """Pin the clean-sample guess on `cells` to `z` (module docstring). z: (1, C, L, h, w) or (1, C, n_ref + L, h, w)
    normalised latents (padded in front to the sample's frames); cells: (1, 1, n_ref + L, h, w) bool (padded in front
    with False likewise). release_sigma 0 = hold to the end (V1); r > 0 = override only while sigma > r (V1dn,
    DATENeRF 0.775). z and cells follow the sample's device / dtype lazily (fp32 x0 on the GPU in the pipe). Returns an
    Undo whose .log holds one {"step", "sigma", "pinned"} per scheduler step."""
    cells = cells.bool()
    log = []
    cache = {}

    def target(ref):
        key = (ref.device, ref.dtype, ref.shape[2])
        if key not in cache:
            T = ref.shape[2]
            cc = _pad_front(cells.to(ref.device), T)
            cache.clear()
            cache[key] = (_pad_front(z.to(device=ref.device, dtype=ref.dtype), T), cc)
        return cache[key]

    def active(sigma):
        on = sigma_q(sigma) > float(release_sigma)
        log.append({"step": int(sched.step_index), "sigma": float(sigma), "pinned": bool(on)})
        return on

    if hasattr(type(sched), "convert_model_output"):                    # UniPC (and other multistep solvers)
        orig = sched.convert_model_output
        state = {"was_on": False}

        def convert_model_output(model_output, *args, sample=None, **kwargs):
            x0 = orig(model_output, *args, sample=sample, **kwargs)
            on = active(sched.sigmas[sched.step_index])
            if state["was_on"] and not on and hasattr(sched, "lower_order_nums"):
                # first released step: the history still holds z on the pinned cells, so the order-2 predictor
                # would read the jump z -> model x0 as a slope and pull those cells ~1.5x; restart the multistep
                # warm-up (step() takes this_order = min(order, lower_order_nums + 1) right after this call, so the
                # predictor of this step is first order; the corrector, built from the previous step, is unchanged)
                sched.lower_order_nums = 0
                log[-1]["restart"] = True
            state["was_on"] = on
            if not on:
                return x0
            zz, cc = target(x0)
            return torch.where(cc, zz, x0)
        return Undo([_patch(sched, "convert_model_output", convert_model_output)], log)

    orig_step = sched.step                                               # Euler: pin through the velocity

    def step(model_output, timestep, sample, *args, **kwargs):
        if sched.step_index is None:
            sched._init_step_index(timestep)
        sigma = sched.sigmas[sched.step_index]
        if active(sigma) and float(sigma) > 0:
            s32 = sample.float()
            zz, cc = target(s32)
            v = (s32 - zz) / float(sigma)                                # the velocity whose x0 is z
            model_output = torch.where(cc, v, model_output.float())
        return orig_step(model_output, timestep, sample, *args, **kwargs)
    return Undo([_patch(sched, "step", step)], log)


# ====================================================================== V2: group masks
def group_max_masks(mask_, temporal=4):
    """(C, F, h, w) mask channel at full frame rate -> (C, L, h, w): latent 0 = frame 0, latent k = max over frames
    4k-3..4k (its own causal VAE group), instead of prepare_masks' nearest-exact pick of one frame (which for 81 frames
    reads frame 4k+1, the first frame of the NEXT group, for latents 1-6, and frame 1 for latent 0)."""
    C, Fr, h, w = mask_.shape
    if (Fr - 1) % temporal:
        raise ValueError(f"{Fr} frames: VACE needs {temporal}k + 1")
    rest = mask_[:, 1:].reshape(C, (Fr - 1) // temporal, temporal, h, w).amax(2)
    return torch.cat([mask_[:, :1], rest], 1)


def patch_group_masks(pipe):
    """Replace pipe.prepare_masks by the group-max version (V2). The body is WanVACEPipeline.prepare_masks
    (P:581-631) with the temporal nearest-exact interpolate swapped for group_max_masks; the 8 x 8 -> 64-channel
    unfold and the zero reference-slot padding are unchanged. Returns an Undo."""

    def prepare_masks(mask, reference_images=None, generator=None):
        if isinstance(generator, list):
            raise ValueError("Passing a list of generators is not yet supported.")
        if reference_images is None:
            reference_images = [[None] for _ in range(mask.shape[0])]
        elif mask.shape[0] != len(reference_images):
            raise ValueError(f"Batch size of `mask` {mask.shape[0]} and length of `reference_images` "
                             f"{len(reference_images)} does not match.")
        if mask.shape[0] != 1:
            raise ValueError("Generating with more than one video is not yet supported.")
        tr = pipe.transformer if pipe.transformer is not None else pipe.transformer_2
        patch = tr.config.patch_size[1]
        sp, tp = pipe.vae_scale_factor_spatial, pipe.vae_scale_factor_temporal
        out = []
        for mask_, refs in zip(mask, reference_images):
            _, num_frames, height, width = mask_.shape
            new_h = height // (sp * patch) * patch
            new_w = width // (sp * patch) * patch
            m = mask_[0].view(num_frames, new_h, sp, new_w, sp).permute(2, 4, 0, 1, 3).flatten(0, 1)
            m = group_max_masks(m, tp)
            if len(refs) > 0:
                m = torch.cat([torch.zeros_like(m[:, :len(refs)]), m], 1)
            out.append(m)
        return torch.stack(out)
    return Undo([_patch(pipe, "prepare_masks", prepare_masks)])


def generate_masks_group(cls_seq, g_dilate=16, temporal=4, frame0_keep=True):
    """(T, H, W) class maps -> (T, H, W) bool VACE generate masks WITHOUT the mask chain (V2): per frame generate =
    not K, plus G dilated by g_dilate px (as vse_masks.generate_masks), then every frame of latent group k takes the
    OR over that group's own frames only. With the group-max prepare_masks the mask channel of latent k then equals
    its frames' mask, so no later group needs to leak into it. Frame 0 (the key) is kept (frame0_keep)."""
    cls_seq = torch.as_tensor(cls_seq)
    gen = (cls_seq != vm.K_CLS) | vm.dilate(cls_seq == vm.G_CLS, g_dilate)
    M = torch.zeros_like(gen)
    for g in vm.latent_groups(cls_seq.shape[0], temporal):
        M[g] = gen[g].any(0)
    if frame0_keep:
        M[0] = False
    return M


# ====================================================================== V5: layout start (SDEdit)
def _start_index(sigmas, sigma_start):
    """Schedule index whose sigma is nearest to sigma_start, among the steps (the last sigma is the end, never a start;
    a tie goes to the earlier, noisier step). Nearest, not "first <= sigma_start": the plan writes 0.92 for step 6
    (0.92317), which a "<=" rule would turn into step 7 (0.908). stats init_sigma_actual records the real s0."""
    n = len(sigmas) - 1
    if n < 1:
        raise ValueError("init sigma: the schedule has no steps")
    d = [abs(float(sigmas[k]) - float(sigma_start)) for k in range(n)]
    return min(range(n), key=lambda k: (d[k], k))


def install_sdedit(sched, sigma_start, steps=30):
    """Start sampling at the step whose sigma is nearest to sigma_start (V5; V8 later): wrap sched.set_timesteps (called
    inside pipe.__call__) so that after the normal schedule is built, timesteps and sigmas start at that index; the
    step counter starts at 0 of the sliced schedule (set_begin_index), the multistep history is empty as after any
    set_timesteps. Returns (s0, Undo): s0 = the actual start sigma, computed on a copy of the scheduler for `steps`
    steps; the caller passes latents = (1 - s0) * z_init + s0 * noise with the pipeline's own noise (pipeline_noise).
    The pipe must then run with num_inference_steps == steps (refused otherwise)."""
    ref = copy.deepcopy(sched)
    ref.set_timesteps(int(steps))
    k0 = _start_index(ref.sigmas, sigma_start)
    s0 = float(ref.sigmas[k0])
    orig = sched.set_timesteps
    log = []

    def set_timesteps(num_inference_steps=None, device=None, *args, **kwargs):
        orig(num_inference_steps, device, *args, **kwargs)
        if num_inference_steps != int(steps):
            raise ValueError(f"sdedit hook built for {steps} steps, the pipe asked for {num_inference_steps}")
        k = _start_index(sched.sigmas, sigma_start)
        sched.timesteps = sched.timesteps[k:]
        sched.sigmas = sched.sigmas[k:]
        sched.num_inference_steps = len(sched.timesteps)
        if hasattr(sched, "set_begin_index"):
            sched.set_begin_index(0)
        log.append({"start_index": int(k), "s0": float(sched.sigmas[0]), "steps_run": int(len(sched.timesteps))})
    return s0, Undo([_patch(sched, "set_timesteps", set_timesteps)], log)


def sdedit_latents(z_init, noise, s0):
    """(1 - s0) * z_init + s0 * noise in float32; z_init padded in front to the noise's frames (reference slots get
    z_init's own reference latent when the caller prepends it, else 0)."""
    z = _pad_front(z_init.float().to(noise.device), noise.shape[2])
    return (1.0 - float(s0)) * z + float(s0) * noise
