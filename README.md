# Audio-Driven-3D-Talking-Head-Video

Given a 3D face mesh of a person, a few photos of them and a speech recording, the system produces a video of a
relightable 3D Gaussian head that speaks the audio.

The system is a FLAME-based pipeline.

## Method overview

```
 01 synthetic test inputs: identity mesh + 4 photos with ground truth (skin, pink lips, eyes)
                                                        │
 identity mesh ──► 02 registration to FLAME ──► rigged identity + mouth region + cavity/teeth/tongue
                                                        │
 VOCASET ──► 04a PCA motion basis ──► 04b Audio2Motion ──► 04c articulation gain
                                                        │
 1-5 photos ──► 05 landmark fit (pose, expression, jaw) + albedo / SH lighting
                                                        │
                    06 mesh-rigged Gaussian avatar ◄────┘
                                                        │
 speech audio ──────────────────────────────► 07 audio → 3D motion → rendered video
```

Step 03 (lip point cloud) is not part of this pipeline: it was a learning trial, described in
[Lip cloud trial](#lip-cloud-trial).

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

## Evaluation

This project was built on a CPU-only laptop; only the Audio2Motion training of step 4b
was run on a free Kaggle GPU. The current version is a working
starting point, and I am trying to improve it step by step against the evaluation parameters below.

Evaluation uses the synthetic identity of step 01 and the unseen VOCASET test speakers.
Each step writes its figures and metrics to `outputs/`. Errors (mm, px, degrees, radians) are
better when lower; PSNR, SSIM and correlation are better when higher.

| Step | Evaluation parameters | Compared against |
|---|---|---|
| 02 Geometry | Face count and boundary loops after mouth refinement; number of teeth and mouth pixels showing through the skin (should be 0) | - |
| 4a Motion representation | Mean worst-lip-vertex error on the test speakers | No motion; FLAME with 100 expression parameters |
| 4b-4c Audio to motion | Lip vertex error (LVE); jaw-mode correlation; lip-gap variation relative to the recording; mean temporal misalignment (MTM) | Zero motion; mean pose; single model vs. ensemble of seeds |
| 05 Photo fitting | Landmark error (px and % of inter-ocular distance); head rotation and jaw-opening error against the ground truth; lip-motion error; leave-one-photo-out PSNR | Landmark-only start (PnP); neutral mouth; baked colour average |
| 06 Gaussian avatar | PSNR and SSIM on the held-out photo | Textured mesh under the same protocol |
| 07 Generation | LVE, lip-gap correlation and MTM against the recording on test-speaker sentences | Mean pose |

### What counts as a good value

The reference points are this project's own baselines and limits, so every number can be
read against them. The rough guides are rules of thumb for this setup, not published
thresholds; the exception is the timing guide, which follows ITU-R BT.1359 [3].

| Parameter | Better | Reference points | Rough guide |
|---|---|---|---|
| LVE (mm) | lower | 0.81 mm: best this motion representation can do (step 4a); 5.71 mm: mouth held still in its average pose; 6.73 mm: mouth closed | above 5.7: no better than a still mouth; 4-5: follows the speech, visibly off; below 3: target |
| Jaw-mode / lip-gap correlation | higher (max 1) | 0: unrelated to the recording; 1: opens and closes exactly in step | 0.8 or more: good; 0.6-0.8: fair, misses some syllables; below 0.5: poor |
| Lip-gap variation | closest to 1 | 1: moves as much as the real speaker | 0.8-1.2: natural; below 0.7: muted, mumbling; above 1.2: exaggerated |
| MTM (ms) | lower | one video frame is 33 ms at 30 fps | below 45: viewers do not notice; 45-125: noticeable at times; above 125: clearly out of sync |
| Signed offset (ms) | closest to 0 | positive: the mouth moves after the sound | within ±33 (one frame): good. A late mouth is noticed sooner (from about 45 ms) than an early one (about 125 ms) [3] |
| Landmark error (% of inter-ocular distance) | lower | 2.87 %: landmark-only start (PnP) | below 2 %: tight fit; 2-5 %: fair; above 5 %: visibly misaligned |
| Head rotation error (°) | lower | 0° | below 3°: good; above 5°: visible |
| Jaw-opening error (rad) | lower | speech opens the jaw up to about 0.12 rad | below 0.03 rad (under 2°): good |
| Lip-motion error (mm) | lower | 6.85 mm: neutral mouth | below 2-3 mm: good |
| PSNR (dB) | higher | each +3 dB halves the squared pixel error | above 30: excellent; 25-30: good; 20-25: fair; below 20: poor |
| SSIM | higher (max 1) | 1: identical | above 0.95: very close; 0.90-0.95: good; below 0.85: poor |
| Render time (s per frame) | lower | real time needs 0.033 s per frame | - |

## Results

All results come from the synthetic identity of step 01 and the unseen VOCASET test speakers.
Figures and full metrics are in `outputs/`. "Previous version" is the last committed
pipeline, whose steps 04c and 07 used Audio2Motion v1. Only the audio-to-motion steps (4b, 4c, 07) changed in
this version.

| Step | Parameter | Result | Previous version | Baseline | Good |
|---|---|---|---|---|---|
| 02 Geometry | Teeth; mouth pixels showing through the skin | 28 teeth (with gums and tongue); 0 px | unchanged | - | 0 px |
| 4a Motion representation | Mean worst-lip-vertex error (PCA, 128 components) | 0.81 mm | unchanged | No motion: 6.85 mm; FLAME-100: 3.35 mm | below 1 mm |
| 4b Audio to motion | Test LVE; jaw-mode correlation (gain 1) | **4.01 mm; 0.83** | v1: 4.89 mm; 0.65 (v2: 4.93 mm; 0.68) | Mean pose: 5.71 mm; zero motion: 6.73 mm | below 3 mm; 0.8 or more |
| 4c Articulation gain | Gain; lip-gap variation; LVE | **1.31; 0.85** (0.65 without gain); **3.97 mm** (4.09 mm without) | 1.62; 0.76 (0.47); 5.04 mm (4.96 mm) | Recording: 1.0 | 0.8-1.2; below 3 mm |
| 4c Articulation gain | Lip-gap correlation; MTM; signed offset | **0.84; 37 ms; +7 ms** | 0.65; 85 ms; +35 ms | - | 0.8 or more; below 45 ms; within ±33 ms |
| 05 Photo fitting | Landmark error | 2.27 px (1.68 % of inter-ocular distance) | unchanged | PnP start: 3.88 px | below 2 % |
| 05 Photo fitting | Head rotation error; jaw-opening error | 2.75°; 0.024 rad | unchanged | - | below 3°; below 0.03 rad |
| 05 Photo fitting | Lip-motion error | 2.07 mm | unchanged | Neutral mouth: 6.85 mm | below 2-3 mm |
| 05 Photo fitting | Leave-one-photo-out PSNR | 24.36 dB | unchanged | Baked colour average: 20.48 dB | above 25 dB |
| 06 Gaussian avatar | PSNR / SSIM on the held-out photo | 27.83 dB / 0.956 | unchanged | Textured mesh: 26.23 dB / 0.956 | above 25 dB / above 0.95 |
| 07 Generation | LVE; lip-gap correlation | **4.68 mm; 0.85** | 5.59 mm; 0.64 | Mean pose: 6.38 mm | below 3 mm; 0.8 or more |
| 07 Generation | MTM; signed offset | 35 ms; −11 ms | not measured | - | below 45 ms; within ±33 ms |
| 07 Generation | Render time | about 1 s per frame (CPU, 256 px) | unchanged | - | - |

In short: of the gap between a still mouth (5.71 mm) and the best the motion
representation allows (0.81 mm), v3 closes 35 % (v1: 14 %). On average, mouth timing is now
below what viewers notice. Correlation and lip-gap variation are in the good range; LVE is still above the
3 mm target.

### What changed in v3

- **Audio features**: a learned weighted mix of all 13 layers of WavLM base+ instead of the last
  layer of wav2vec 2.0 (`--feature wavlm_mix`). The last layer of wav2vec 2.0 is tuned for
  speech-to-text and has lost much of the timing and articulation detail the mouth needs.
  See [How the audio model works](#how-the-audio-model-works).
- **Seed ensemble**: 5 models trained with different random seeds, with their predictions averaged
  (`--seeds 5`).
- **Timing metric**: mean temporal misalignment (MTM [2], `tinypt/lipsync.py`) is measured in
  steps 4b, 4c and 07.
- **Articulation gain** re-fitted on the validation speakers: 1.31 (v1 needed 1.62, because the
  v3 model already moves the mouth more).
- **Training notebook**: `notebooks/04b_train_kaggle_v3_feature_seed_sweep.ipynb` replaces the
  v1 and v2 notebooks. The v1 and v2 checkpoints were removed from `outputs/` (they are still in
  the git history).

### How the audio model works

The audio model has two parts: a pre-trained speech model that we only use to extract
features, and our own network, which we trained on VOCASET.

```
 audio ──► WavLM (frozen) ──► layer 0  ──┐
                              layer 1  ──┤
                              ...        ├──► weighted average ──► Audio2Motion ──► face motion
                              layer 12 ──┘    (13 learned weights)  (Transformer)
 └───── pre-trained by Microsoft ────────┘    └──────── trained by us on VOCASET ────────┘
```

| Part | Source | Trained by us? |
|---|---|---|
| WavLM base+ (about 95 million parameters) | Microsoft, pre-trained | No, frozen |
| 13 layer-mix weights | Our model | Yes, on VOCASET |
| Audio2Motion Transformer (with a 1D convolution) | Our model | Yes, on VOCASET |

- **Layer mix**: mixes the 13 layers inside WavLM; it does not mix WavLM with HuBERT or
  wav2vec 2.0. WavLM gives 13 versions of the features for each moment of audio, and our model
  learns how much of each version to use. It favours layers 5-7.
- **HuBERT and wav2vec 2.0**: used only for comparison. We ran the same experiment with each of
  them in WavLM's place and kept WavLM because it had the lowest validation error
  ([Feature sweep](#feature-sweep)). The three are never combined.
- **Seed ensemble**: averages the outputs of 5 copies of our Audio2Motion model, trained with
  different random seeds. All 5 use the same WavLM features.

### Audio to motion: v3 against its predecessors

v1 is the model that the previous version deployed. v2 was a trial with stronger regularisation,
an amplitude loss and speed augmentation. It raised jaw correlation slightly but made LVE worse,
so it was never deployed or calibrated.

Step 4b, unseen test speakers, no gain:

| Model | Test LVE (mm) | Val LVE (mm) | Jaw-mode correlation | Jaw-motion range vs. recording |
|---|---|---|---|---|
| v1: wav2vec 2.0 last layer | 4.89 | 3.86 | 0.65 | not measured |
| v2: v1 + regularisation, amplitude loss, speed augmentation | 4.93 | 3.86 | 0.68 | 0.54 |
| **v3: WavLM layer mix, 5 seeds** | **4.01** | **3.30** | **0.83** | **0.65** |
| v3 against v1 | −0.88 mm (−18 %) | −0.56 mm (−14 %) | +0.18 | - |

Step 4c, unseen test speakers, as used by the pipeline (with the fitted gain):

| Model | Gain | LVE (mm) | Lip-gap correlation | Lip-gap variation | MTM (ms) | Signed offset (ms) |
|---|---|---|---|---|---|---|
| v1 | 1.62 | 5.04 (4.96 at gain 1) | 0.65 | 0.76 (0.47 at gain 1) | 85 | +35 |
| **v3** | 1.31 | **3.97** (4.09 at gain 1) | **0.84** | **0.85** (0.65 at gain 1) | **37** | **+7** |
| v3 against v1 | - | −1.07 mm (−21 %) | +0.19 | +0.09 | −48 ms (−56 %) | 28 ms closer to 0 |

The gain only scales the motion, so it cannot change correlation or timing. With v1 it made LVE
slightly worse (4.96 → 5.04 mm) in exchange for more movement. With v3 it improves both, because the motion it scales
is better timed.

Step 07, test clip of 3 sentences of speaker 170809_00138 (10.5 s):

| Model | LVE (mm) | LVE without gain (mm) | Lip-gap correlation | Mean lip gap (mm, recording 23.4) | Lip-gap std (mm, recording 4.51) | MTM (ms) |
|---|---|---|---|---|---|---|
| v1 | 5.59 | 5.74 | 0.64 | 18.8 | 2.88 | not measured |
| **v3** | **4.68** | **4.86** | **0.85** | **20.0** | **3.54** | **35** (offset −11) |

### Feature sweep

Step 4b, ensembles of 5 seeds, gain 1 (`outputs/flame_pipeline/04b_feature_seed_sweep`). The
single-model column is the mean ± standard deviation over the 5 seeds.

| Audio features | Test LVE (mm) | Single-model test LVE (mm) | Val LVE (mm) | Test jaw-mode correlation | Test lip-gap correlation | Test MTM (ms) |
|---|---|---|---|---|---|---|
| wav2vec 2.0, last layer | 4.74 | 4.81 ± 0.04 | 3.77 | 0.70 | 0.71 | 75 |
| wav2vec 2.0, layer mix | 3.97 | 4.06 ± 0.16 | 3.35 | 0.83 | 0.82 | 38 |
| HuBERT, layer mix | 3.93 | 3.99 ± 0.12 | 3.36 | 0.84 | 0.83 | 39 |
| **WavLM, layer mix (v3)** | 4.01 | 4.08 ± 0.13 | **3.30** | 0.83 | **0.84** | **35** |

Mixing all layers of the speech model gives most of the gain. The network weights the middle
layers (5-7) most and nearly ignores the top layers that wav2vec 2.0 tuned for speech-to-text
(`layer_weights.png`). The three layer-mix features are within seed-to-seed noise of each other.
WavLM was kept because it is best on the validation speakers; choosing on the test columns
would overfit the test set. Averaging 5 seeds lowers LVE by a further 0.06-0.08 mm.

## Lip cloud trial

**<ins>Step 03 (lip point cloud processing) was implemented only to understand how a
PointTalk-style lip point cloud works. It is not used to generate the video, to train the
audio model or to compute any of the results above.</ins>**

PointTalk [1] drives its talking head with a dynamic point cloud of the lips. Before choosing
how this project would represent mouth motion, step 03 rebuilds that idea on the FLAME mesh
to learn how such a cloud is made, how it is converted back into a mesh, and how accurate the
round trip is. It also checks whether the cloud could serve as the motion representation.

What step 03 does (`scripts/flame_pipeline/03_lip_pointcloud.py`, `tinypt/geometry/point_cloud.py`):

- **Mesh → points**: dense, area-weighted samples on the refined mouth region plus the
  inner-lip ring, reduced by farthest-point sampling to 512 points. Every point is a fixed
  barycentric combination of mesh vertices, so the whole cloud is one sparse matrix,
  `P = B·V`. B does not depend on the identity, so the same B gives the lip cloud of any
  FLAME head.
- **Points → mesh**: Laplacian editing. The mesh keeps its local shape (differential
  coordinates) while the points pull it as soft handles; this is one sparse least-squares solve.
- **Check**: known FLAME expression and jaw motions of the identity are turned into lip
  clouds and back into meshes, and compared with the originals.

| Parameter | Result | Baseline | Good |
|---|---|---|---|
| Mean vertex error of the mouth rebuilt from the cloud | 0.38 mm | Jaw rig alone: 6.56 mm | below 1 mm |
| Chamfer distance, rebuilt vs. original cloud | 0.06 mm | - | - |
| Points; inner-lip ring points; vertices per point in B | 512; 32; 4.9 | - | - |

Figures and metrics are in `outputs/flame_pipeline/03_lip_cloud/`.

Why the pipeline does not use it: VOCASET records the whole face as FLAME meshes, so the
audio model predicts motion for the whole mesh directly (PCA basis, step 4a). That covers the
jaw, cheeks and chin as well as the lips and needs no conversion between points and mesh. A
lip cloud can still be computed from any predicted mesh with `P = B·V`, so step 03 remains a
tested starting point if mouth motion ever arrives as points, for example from video
tracking or a depth sensor. Nothing after step 03 reads its outputs, so
`python run_pipeline.py --skip 03` gives the same results.

## Limitations

- Evaluation of the photo and avatar steps uses a synthetic identity; real scans and photos
  go through the same code but have not been evaluated quantitatively.
- The synthetic photos show no teeth (the open mouth is a dark gap). The teeth, gums, tongue
  and mouth cavity are therefore modelled geometry with fixed colours, not learned from the
  photos, and the inside of the mouth is left out of the step-06 training loss.
- Lip sync is measured on the 3D mesh (LVE, MTM); image-based lip-sync scores (SyncNet LSE-C /
  LSE-D) are not computed.
- Rendering runs on the CPU at 256 × 256 pixels (about 1 s per frame).
- The predicted mouth still moves less than the recorded one (0.85 of its range after the
  gain) and does not adapt to a speaker's mouth size: on test speaker 170809_00138 it stays
  about 3 mm more closed than the recording.
- The audio model is trained on 8 VOCASET speakers; LVE (3.97 mm) is still above the 3 mm target.

## References

[1] Y. Xie, T. Feng, X. Zhang, X. Luo, Z. Guo, W. Yu, H. Chang, F. Ma and F. R. Yu.
    *PointTalk: Audio-Driven Dynamic Lip Point Cloud for 3D Gaussian-based Talking Head
    Synthesis.* Proceedings of the AAAI Conference on Artificial Intelligence, 39(8),
    8753-8761, 2025. [arXiv:2412.08504](https://arxiv.org/abs/2412.08504)

[2] L. Chae-Yeon, O. Hyun-Bin, H. EunGi, K. Sung-Bin, S. Nam and T.-H. Oh.
    *Perceptually Accurate 3D Talking Head Generation: New Definitions, Speech-Mesh
    Representation, and Evaluation Metrics.* Proceedings of the IEEE/CVF Conference on
    Computer Vision and Pattern Recognition (CVPR), 21065-21074, 2025.

[3] ITU-R Recommendation BT.1359-1. *Relative timing of sound and vision for
    broadcasting.* International Telecommunication Union, 1998.
