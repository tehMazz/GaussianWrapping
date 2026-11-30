#!/usr/bin/env python3
"""Export finished Omni-3DEdit benchmark scenes to $IP/benchmark/results/<dataset>/<scene>/omni3dedit/
(renders/<stem>.png + meta.json, CONTRACT.md section 2). Rerunnable; unfinished scenes are skipped.

    python adaptation/bench_collect.py [--dataset 360-USID|SPIn-NeRF] [--scene S]
"""

from __future__ import annotations

import argparse
import datetime
import json
import shutil
import subprocess
from pathlib import Path

from PIL import Image

REPO = Path(__file__).resolve().parents[1]
IP = REPO.parent
SCENES = {"360-USID": ["carton", "cone", "cookie", "newcone", "plant", "skateboard", "sunflower"],
          "SPIn-NeRF": ["1", "2", "3", "4", "7", "9", "10", "12", "book", "trash"]}
DEVIATIONS = [
    "protocol = the authors' 360-USID protocol (GitHub issue #2): graphdeco 3DGS (official, 30k) on the training "
    "views with the object, rendered at the GT test cameras = Omni-3DEdit source views; no 3DGS refit from edited views",
    "reference: one benchmark reference for all chunks (their loader, one JSON), not a 'close GT view' per chunk as "
    "the authors did; default CFG for every scene (the authors tuned CFG on failures)",
    "output: 576^2 centred crop pasted back over the source render at GT size; the bands outside the crop "
    "(never seen by the model) are the with-object 3DGS render; no colour mean alignment (the authors align "
    "mean pixel value before metrics)",
    "env: torch 2.5.1 + xformers 0.0.28.post3 wheels; basicsr functional_tensor import patched; SD2.1-base VAE "
    "from sd2-community (byte-identical); VGGT load_fn shim for their modified loader",
]
DS_DEV = {
    "360-USID": ["reference: dataset reference/ image (a training view), its with-object photo as source view 0"],
    "SPIn-NeRF": ["reference: shared LaMa reference $IP/data/SPIn-NeRF_ref/<scene> (the repo names no 2D editor for "
                  "removal other than 'image editing models')",
                  "COLMAP SIMPLE_RADIAL 4032x2268 -> PINHOLE 1008x567 (k1 dropped); train = last 60 images_4, test = first 40",
                  "3DGS init: the dataset points3D.bin has rgb = 0 everywhere (graphdeco learns nothing from it); points "
                  "coloured with their mean projection colour in the training images"],
}


def jobs(model: Path) -> tuple[list[int], float]:
    ids, secs = [], 0.0
    f = model / "bench_jobs.txt"
    if f.exists():
        for line in f.read_text().splitlines():
            p = line.split()
            if len(p) >= 2:
                if p[0].isdigit():
                    ids.append(int(p[0]))
                secs += float(p[1])
    return ids, secs


REFIT = [
    "VARIANT (ours, secondary): Omni-3DEdit edits the training views (reference + 9 per chunk), the 576^2 crops "
    "are pasted into the photos inside the dataset train masks dilated 10 px (4 px feather), views whose mask "
    "leaves the crop by > 1 % are dropped, graphdeco 3DGS (30k) is refit on them and rendered at the GT test cameras",
]


def collect(dataset: str, scene: str, variant: str = "official") -> str:
    m = REPO / "output" / dataset / scene
    if variant == "refit":
        m = m / "refit"
    vj = REPO / "data" / "bench" / dataset / scene / "views.json"
    if not vj.exists():
        return f"skip {dataset}/{scene}: not prepared"
    test = json.loads(vj.read_text())["test"]
    final = m / "final"
    have = [s for s in test if (final / f"{s}.png").exists()]
    if len(have) != len(test):
        return f"skip {dataset}/{scene}: {len(have)}/{len(test)} final renders"
    if dataset == "360-USID":
        gt = sorted((IP / "data" / "360-USID" / scene / "test_images").iterdir())
    else:
        gt = sorted((IP / "data" / "SPIn-NeRF" / scene / "images_4").glob("*.png"))[:40]
    assert [p.stem for p in gt] == test, "test stems differ from the GT stems"
    method = "omni3dedit" if variant == "official" else "omni3dedit_refit"
    out = IP / "benchmark" / "results" / dataset / scene / method
    if out.exists():
        shutil.rmtree(out)
    (out / "renders").mkdir(parents=True)
    for s in test:
        shutil.copy(final / f"{s}.png", out / "renders" / f"{s}.png")
    size = Image.open(final / f"{test[0]}.png").size
    ids, secs = jobs(m)
    commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    meta = {
        "method": method,
        "commit": commit,
        "steps": (["3dgs (graphdeco, training views with object)", "render at test cameras (source views)",
                   "omni3dedit remove (SEVA-based, reference + 9 views per chunk, VGGT poses)", "paste 576^2 crop back"]
                  if variant == "official" else
                  ["omni3dedit remove on the training views (reference + 9 per chunk)", "compose inside train masks",
                   "3dgs refit (graphdeco 30k)", "render test cameras"]),
        "gpu_hours": round(secs / 3600, 2),
        "slurm_jobs": ids,
        "native_resolution": [576, 576] if variant == "official" else list(size),
        "output_resolution": list(size),
        "reference": "dataset" if dataset == "360-USID" else "lama",
        "deviations": (DEVIATIONS if variant == "official" else DEVIATIONS[3:] + REFIT) + DS_DEV[dataset],
        "finished": datetime.datetime.fromtimestamp((final / f"{test[-1]}.png").stat().st_mtime).isoformat(timespec="minutes"),
        "source": str(final),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    return f"ok {dataset}/{scene}/{method}: {len(test)} renders {size[0]}x{size[1]}"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", choices=list(SCENES))
    p.add_argument("--scene")
    a = p.parse_args()
    for ds in [a.dataset] if a.dataset else SCENES:
        for sc in [a.scene] if a.scene else SCENES[ds]:
            print(collect(ds, sc))
            msg = collect(ds, sc, "refit")
            if not msg.startswith("skip"):
                print(msg)


if __name__ == "__main__":
    main()
