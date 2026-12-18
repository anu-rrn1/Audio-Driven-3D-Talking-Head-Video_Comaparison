# Setup and running

[← Back to the README](README.md)

## Repository layout

```
tinypt/                    library
  geometry/                mesh.py, registration.py, mouth.py,
                           point_cloud.py (lip cloud trial, step 03 only)
  flame/                   model.py (FLAME in PyTorch), landmarks.py (MediaPipe embedding)
  audio/                   features.py (wav2vec 2.0 / HuBERT / WavLM, last layer or all layers),
                           audio2motion.py (network, layer mix, seed ensemble), vocaset.py (motion dataset)
  rendering/               rasterizer.py, splatting.py, gaussian_avatar.py
  lipsync.py               lip-sync timing metric (MTM, derivative dynamic time warping)
  visualization.py, subtitles.py, metrics.py, io_utils.py, config.py
scripts/flame_pipeline/    steps 01-07 (step 03 is the lip cloud trial; no other step uses it)
configs/default.yaml       all hyper-parameters
notebooks/                 Kaggle GPU training of step 4b (v3: feature sweep, 5 seeds per feature)
tests/                     unit checks: geometry and FLAME, Audio2Motion layer mix and ensemble, MTM
outputs/                   results of every step (figures, metrics, videos)
data/                      inputs and intermediate files
```

Each script reads its inputs from `data/` (or an earlier step's outputs), writes
intermediate arrays to `data/identity/`, and writes figures, metrics
and videos to `outputs/flame_pipeline/<step>/`.

## Setup

Python 3.10 or 3.11.

```bash
python -m venv .venv
.venv\Scripts\activate                # Linux / macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
python tests/test_geometry.py         # needs no external data
python tests/test_lipsync.py          # likewise
python tests/test_audio2motion.py     # likewise; downloads no speech model
```

External data (free registration, not redistributable):

- FLAME 2020 from https://flame.is.tue.mpg.de: put `generic_model.pkl` in `data/flame/`.
  `FLAME_masks.pkl` is optional; without it the lip region is derived from the mouth-hole
  boundary of the template.
- VOCASET from https://voca.is.tue.mpg.de, for steps 4a-4c and 7: put it in `data/vocaset/`.

## Running

```bash
python run_pipeline.py                         # all steps of the FLAME pipeline
python run_pipeline.py --from 05               # resume from step 05
python run_pipeline.py --skip 03               # leave out the lip cloud trial
```

Single steps run as scripts, e.g. `python scripts/flame_pipeline/07_generate_video.py --wav speech.wav`.
To use real inputs, pass your own mesh to step 02 (`--mesh face.obj`) and a photo folder to
step 05 (`--photos <folder>`). Step 4b is best trained on a GPU:
`notebooks/04b_train_kaggle_v3_feature_seed_sweep.ipynb` runs it on Kaggle for every audio
feature (`--feature wav2vec2 | wav2vec2_mix | hubert_mix | wavlm_mix`; the `_mix` options mix all
layers of the speech model with learned weights), averaging 5 trained models each (`--seeds 5`).
Re-fit the gain in step 4c for an ensemble: it moves a little less.
The step-4b defaults reproduce the model that steps 04c and 07 use
(`04b_audio2motion_v3_wavlm_mix_ensemble`: WavLM layer mix, 5 seeds); pass `--ckpt` to use another one.
