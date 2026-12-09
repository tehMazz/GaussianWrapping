# Checkpoints on OneDrive

Links to the model weights we keep on OneDrive, and how to get them onto another machine (the BakerH VM).

## DOT3D weights (object relighting, recipe RL-A1c)

**Link:** <https://fbk-my.sharepoint.com/:f:/g/personal/amazzucchelli_fbk_eu/IgBWHTfKXsDQRpGUhVHcSTfnAUwtzRhjdFiOLfaZH2hoabk>

- OneDrive path: `leonardo_ckpts/weights/dot3d` (rclone: `fbk:leonardo_ckpts/weights/dot3d`).
- Size: 23 files, 31.6 GiB (33.9 GB).
- Who can open it: only people the folder is already shared with, after signing in. The link gives nobody new
  access; opened without signing in it answers "403 forbidden" (checked 2026-12-09). To give someone access, share
  the folder with their account in OneDrive.
- Licence: research use only. DOT3D is under the Inria licence in the folder (`LICENSE`); `flux_parts/` is under the
  FLUX.1 [dev] non-commercial licence. Do not turn this into a public link and do not copy the folder outside the
  project.

### What is in the folder

| Path | Size | What it is |
|---|---|---|
| `image-mask/transformer/` | 23.8 GB | The DOT3D network (the fine-tuned FLUX transformer, image + mask variant) |
| `flux_parts/text_encoder_2/` | 9.5 GB | T5 text encoder |
| `flux_parts/vae/` | 0.34 GB | Image encoder / decoder |
| `flux_parts/text_encoder/` | 0.25 GB | CLIP text encoder |
| `flux_parts/tokenizer/`, `flux_parts/tokenizer_2/` | 4 MB | The two tokenizers |
| `pipeline_dot3d.py`, `LICENSE`, `README.md`, `flux_parts/SOURCE.md` | small | DOT3D's pipeline code, its licence, where the FLUX parts came from |
| `CHECKSUMS.sha256` | small | sha256 of every other file, used by the check below |

### Get it onto a machine

1. Open the link, sign in, and download the folder (the browser gives one zip). With rclone already set up for
   this OneDrive, this does the same: `rclone copy fbk:leonardo_ckpts/weights/dot3d <repo>/checkpoints/dot3d`.
2. Put it at `<repo>/checkpoints/dot3d`, keeping the sub-folders, so that
   `<repo>/checkpoints/dot3d/pipeline_dot3d.py` and
   `<repo>/checkpoints/dot3d/image-mask/transformer/config.json` exist.
   Another place works too: set `DOT3D_DIR=<that folder>` for both scripts below.
3. Check the copy and build the environment: `VERIFY=1 bash scripts/bakerh/dot3d_setup.sh`.
   It compares every file with `CHECKSUMS.sha256` and must end with `SETUP OK`.
4. Run the match: `PLACE=<placement folder> bash scripts/bakerh/dot3d_match.sh`
   (all steps: `docs/handoff/HANDOFF_RELIGHT.md`, section 9).

### Where it came from

Uploaded from Leonardo (`/leonardo_work/IscrC_EditGS/weights/dot3d`) by `slurm/dot3d_upload.sh` on 2026-12-09 and
compared file by file after the upload (0 differences). To upload again after a change:
`sbatch -A IscrC_P2R-GS slurm/dot3d_upload.sh`.
