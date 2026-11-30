#!/usr/bin/env python
"""Slow CPU check of invert_core.denoise_from / invert_ss against the REAL TRELLIS sampler and multi-image injection
of the VoxHammer env's trellis copy (importing trellis takes ~3-4 min on the login node: run this file alone).
    OMP_NUM_THREADS=1 python adaptation/tests/test_invert_complete_trellis.py"""
import os
import sys
from types import SimpleNamespace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ADAPT = os.path.dirname(HERE)
VH = os.path.dirname(ADAPT)
sys.path[:0] = [ADAPT, VH]
os.environ.setdefault("SPARSE_ATTN_BACKEND", "xformers")
os.environ.setdefault("ATTN_BACKEND", "sdpa")
os.environ.setdefault("SPCONV_ALGO", "native")
import invert_core as ic  # noqa: E402


def toy_model(x, t, cond):
    return 0.1 * x + 0.05 * cond.mean() + 1e-4 * t.view(-1, *([1] * (x.dim() - 1)))


def test_real_sampler_and_injection():
    import torch
    from trellis.pipelines import TrellisImageTo3DPipeline
    from trellis.pipelines.samplers import FlowEulerGuidanceIntervalSampler
    params = {"steps": 25, "cfg_strength": 5.0, "cfg_interval": [0.5, 1.0], "rescale_t": 3.0}
    torch.manual_seed(0)
    noise = torch.randn(1, 2, 4, 4, 4)
    cond = {"cond": torch.randn(4, 5, 3), "neg_cond": torch.zeros(1, 5, 3)}
    for mode in ("multidiffusion", "stochastic"):
        sampler = FlowEulerGuidanceIntervalSampler(1e-5)
        holder = SimpleNamespace(sparse_structure_sampler=sampler)
        inject = lambda n: TrellisImageTo3DPipeline.inject_sampler_multi_image(  # noqa: E731
            holder, "sparse_structure_sampler", 4, n, mode=mode)
        with inject(25):  # what run_multi_image does
            ref = sampler.sample(toy_model, noise, cond["cond"], cond["neg_cond"], steps=25, rescale_t=3.0,
                                 cfg_strength=5.0, cfg_interval=[0.5, 1.0], verbose=False).samples
        with inject(25):
            got = ic.denoise_from(sampler, toy_model, noise, 0, cond, params)
        assert torch.allclose(got, ref, atol=0), mode
        assert not hasattr(sampler, "_old_inference_model")  # injection removed
        for i0 in (6, 14, 18):  # a partial run consumes exactly 25 - i0 stochastic views
            x = ic.noise_to(ref, noise, ic.schedule()[i0])
            with inject(25 - i0):
                y = ic.denoise_from(sampler, toy_model, x, i0, cond, params)
            assert y.shape == noise.shape and torch.isfinite(y).all()
        with inject(25):
            traj = ic.invert_ss(sampler, toy_model, ref, cond, params, cfg=0.0)
        assert len(traj) == 26 and torch.equal(traj[25], ref)
    print("  real FlowEulerGuidanceIntervalSampler + inject_sampler_multi_image: denoise_from(i0=0) == sample()")


if __name__ == "__main__":
    import time
    t = time.time()
    test_real_sampler_and_injection()
    print(f"test_real_sampler_and_injection: ok ({time.time() - t:.1f} s)", flush=True)
