"""CPU test of the coords_preserve fix in voxhammer/edit_pipeline.py (upstream issues #8 / #15).

The two statements are read from edit_pipeline.py itself and executed on toy tensors, so the test
checks the code that actually runs (importing edit_pipeline would pull in rembg, trellis, CUDA).

    python adaptation/tests/test_isin_fix.py         # from the VoxHammer repo root
    python -m pytest adaptation/tests/test_isin_fix.py
"""
import os
import re

import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(REPO, "voxhammer", "edit_pipeline.py")


def old_preserve(coords_src, coords_delete):
    # upstream line 543 at f33cd96
    return coords_src[~torch.isin(coords_src, coords_delete).all(dim=1)]


def reference_preserve(coords_src, coords_delete):
    # brute-force row matching (the fix proposed in issue #8)
    hit = (coords_src.unsqueeze(1) == coords_delete.unsqueeze(0)).all(dim=2).any(dim=1)
    return coords_src[~hit]


def new_preserve(coords_src, coords_delete):
    """Execute the live (uncommented) fix lines from edit_pipeline.py."""
    with open(SRC) as f:
        lines = [l.strip() for l in f]
    key_line = [l for l in lines if l.startswith("_vox_key = ")]
    keep_line = [l for l in lines if re.match(r"coords_preserve = coords_src\[", l)]
    assert len(key_line) == 1 and len(keep_line) == 1, "fix not found (or found twice) in edit_pipeline.py"
    ns = {"torch": torch, "coords_src": coords_src, "coords_delete": coords_delete}
    exec(key_line[0], ns)
    exec(keep_line[0], ns)
    return ns["coords_preserve"]


def as_set(c):
    return {tuple(r) for r in c.tolist()}


def test_toy_issue15():
    coords_src = torch.tensor([[10, 20, 30], [10, 21, 31], [10, 22, 32], [11, 20, 30], [15, 25, 35],
                               [11, 21, 30]], dtype=torch.int32)
    coords_delete = torch.tensor([[10, 20, 30], [11, 21, 31]], dtype=torch.int32)
    expected = {(10, 21, 31), (10, 22, 32), (11, 20, 30), (15, 25, 35), (11, 21, 30)}
    old = as_set(old_preserve(coords_src, coords_delete))
    new = as_set(new_preserve(coords_src, coords_delete))
    print("expected preserve:", sorted(expected))
    print("old (isin per value):", sorted(old))
    print("new (row keys):     ", sorted(new))
    assert new == expected
    # (10,21,31), (11,20,30), (11,21,30) have x, y and z each present in coords_delete -> wrongly deleted
    assert old == {(10, 22, 32), (15, 25, 35)}


def test_random_grid64():
    g = torch.Generator().manual_seed(0)
    coords_src = torch.unique(torch.randint(0, 64, (4000, 3), generator=g, dtype=torch.int32), dim=0)
    coords_delete = torch.cat([coords_src[torch.randperm(len(coords_src), generator=g)[:300]],
                               torch.randint(0, 64, (50, 3), generator=g, dtype=torch.int32)])  # some not in src
    new = new_preserve(coords_src, coords_delete)
    ref = reference_preserve(coords_src, coords_delete)
    old = old_preserve(coords_src, coords_delete)
    print(f"random: src {len(coords_src)}  delete {len(coords_delete)}  "
          f"preserve ref {len(ref)}  new {len(new)}  old {len(old)}")
    assert torch.equal(new, ref)  # same rows, same order
    assert len(old) < len(ref)    # the old line deletes extra voxels (editable region inflates)


if __name__ == "__main__":
    test_toy_issue15()
    test_random_grid64()
    print("OK")
