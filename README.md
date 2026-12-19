# Audio-Driven-3D-Talking-Head-Video

**Input:** a 3D face mesh of a person, a few photos of the same person (1-5), a speech recording<br>
**Output:** a video of the person's 3D head speaking the audio

## Methodology

We referred to PointTalk [1] (AAAI 2025), which models the lips as a point cloud and renders the head
with 3D Gaussians. Our project is built around the FLAME face model instead, and learns the person's
look from a few photos rather than a video.

From *Perceptually Accurate 3D Talking Head Generation* [2] (CVPR 2025) we use the lip-sync timing metric,
MTM. It measures how many milliseconds the mouth movements are off from the recording, which lip error alone
does not show. It confirmed that our new audio model is better timed: the timing error fell from 85 ms
in v2 to 37 ms in v3.

The problem is split into three smaller ones, which are then combined:

| Sub-problem | Question | Steps |
|---|---|---|
| **Geometry** | What is this person's 3D head shape, and how can it be animated? | 01-02 |
| **Motion** | Given audio, how should the face move? | 04a-04c |
| **Appearance** | What does this person look like, from any angle and under any lighting? | 05-06 |
| **Combine** | Audio → motion → animated head → video | 07 |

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

Step 03 (lip point cloud) was only a learning trial and is not part of the pipeline; see
[Lip cloud trial](#lip-cloud-trial).

### Datasets and pre-trained models

| Name | What it is | Used for |
|---|---|---|
| VOCASET | 3D face scans of 12 people speaking, with audio | Learning how the face moves with speech (04a-04c), testing (07) |
| Synthetic person | A made-up head and 4 photos with known correct answers | Testing the geometry and photo steps (01, 02, 05, 06) |
| FLAME 2020 | 3D head model with a movable jaw | The head mesh used in every step |
| WavLM | Speech model pre-trained by Microsoft | Turning audio into features (04b, 07) |
| MediaPipe | Ready-made face landmark and person segmentation models | Reading the photos (05, 06) |

### Techniques, file by file

**Geometry**

| File | Technique | Why |
|---|---|---|
| `01_synthetic_inputs.py` | Random FLAME head, rendered as photos | The correct answer is known, so errors can be measured |
| `02_identity_geometry.py` | Similarity alignment; non-rigid ICP if the input mesh is not in FLAME layout | Gives any face mesh the FLAME layout, so it can be animated |
| | Modelled teeth, gums and tongue attached to the head and jaw | FLAME has no mouth interior |

**Motion**

| File | Technique | Why |
|---|---|---|
| `04a_vocaset_motion_basis.py` | PCA (128 components) | Describes the motion of 5,023 points with only 128 numbers |
| `04b_train_audio2motion.py` | Learned mix of all 13 WavLM layers | The middle layers keep the sound and timing detail that lips need |
| | Transformer with a 1D convolution | Lip shape depends on the sounds before and after |
| | Average of 5 models (seed ensemble) | Cancels out random training errors |
| `04c_calibrate_articulation.py` | Articulation gain (one scaling factor) | The model opens the mouth too little; this corrects it without retraining |

Step 04b is explained in more detail in [How the audio model works](#how-the-audio-model-works).

**Appearance**

| File | Technique | Why |
|---|---|---|
| `05_fit_photos.py` | MediaPipe landmarks, PnP, then Adam optimisation | Finds the head pose, expression and jaw opening in each photo |
| | Albedo (skin colour) and spherical-harmonics lighting | Separates skin colour from light, so the lighting can be changed |
| `06_gaussian_avatar.py` | 3D Gaussian Splatting, attached to the mesh | Looks closer to the photos than a textured mesh and moves with the face |
| | L1 + SSIM loss | Matches both the colours and the structure of the photos |

**Combine**

| File | Technique | Why |
|---|---|---|
| `07_generate_video.py` | Predicted motion added to the person's mesh | VOCASET and our head share the FLAME layout, so the motion transfers directly |
| | Gaussian rendering of every frame | Turns the moving head into a video |

**Evaluation**

| File | Technique | Why |
|---|---|---|
| `tinypt/lipsync.py` | MTM [2], based on derivative dynamic time warping | Measures how early or late the mouth moves, in milliseconds |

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

## [Setup and running →](SETUP.md)

Repository layout, installation, external data and the commands to run the pipeline.

## Evaluation

This project was built on a CPU-only laptop; only the Audio2Motion training of step 4b
was run on a free Kaggle GPU. The current version is a working
starting point, and I am trying to improve it step by step against the evaluation parameters below.

Evaluation uses the synthetic identity of step 01 and the unseen VOCASET test speakers.
Each step writes its figures and metrics to `outputs/`. Errors (mm, px, degrees, radians) are
better when lower; PSNR, SSIM and correlation are better when higher.

### What counts as a good value

The reference points are this project's own baselines and limits, so every number can be
read against them. The rough guides are rules of thumb for this setup, not published
thresholds; the exception is the timing guide, which follows ITU-R BT.1359 [3].

| Parameter | Better | Reference points | Rough guide |
|---|---|---|---|
| LVE, lip vertex error (mm) | lower | 0.81 mm: best this motion representation can do (step 4a); 5.71 mm: mouth held still in its average pose; 6.73 mm: mouth closed | above 5.7: no better than a still mouth; 4-5: follows the speech, visibly off; below 3: target |
| Jaw-mode / lip-gap correlation | higher (max 1) | 0: unrelated to the recording; 1: opens and closes exactly in step | 0.8 or more: good; 0.6-0.8: fair, misses some syllables; below 0.5: poor |
| Lip-gap variation | closest to 1 | 1: moves as much as the real speaker | 0.8-1.2: natural; below 0.7: muted, mumbling; above 1.2: exaggerated |
| MTM, mean temporal misalignment (ms) | lower | one video frame is 33 ms at 30 fps | below 45: viewers do not notice; 45-125: noticeable at times; above 125: clearly out of sync |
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
Figures and full metrics are in `outputs/`.

v3 is the current version; v2 is the previous one (branch `v2-mouth-teeth-pink-lips`), which added the
teeth, gums, tongue and pink lips. v3 changed only the audio-to-motion steps (4b, 4c, 07), so all other
steps give the same results. The v2 column also shows how much v3 changed the value.

| Step | Parameter | v3 result | v2 | Good |
|---|---|---|---|---|
| 02 Geometry | Teeth; mouth pixels showing through the skin | 28 teeth (with gums and tongue); 0 px | same | 0 px |
| 4a Motion representation | Mean worst-lip-vertex error (PCA, 128 components) | 0.81 mm | same | below 1 mm |
| 4b Audio to motion | Test LVE (gain 1) | **4.01 mm** | 4.89 mm (v3: −18 %) | below 3 mm |
| 4b Audio to motion | Jaw-mode correlation | **0.83** | 0.65 (v3: +28 %) | 0.8 or more |
| 4c Articulation gain | LVE (gain 1.31; v2: 1.62) | **3.97 mm** | 5.04 mm (v3: −21 %) | below 3 mm |
| 4c Articulation gain | Lip-gap variation | **0.85** | 0.76 (v3: +0.09) | 0.8-1.2 |
| 4c Articulation gain | Lip-gap correlation | **0.84** | 0.65 (v3: +29 %) | 0.8 or more |
| 4c Articulation gain | MTM; signed offset | **37 ms; +7 ms** | 85 ms (v3: −56 %); +35 ms | below 45 ms; within ±33 ms |
| 05 Photo fitting | Landmark error | 2.27 px (1.68 % of inter-ocular distance) | same | below 2 % |
| 05 Photo fitting | Head rotation error; jaw-opening error | 2.75°; 0.024 rad | same | below 3°; below 0.03 rad |
| 05 Photo fitting | Lip-motion error | 2.07 mm | same | below 2-3 mm |
| 05 Photo fitting | Leave-one-photo-out PSNR | 24.36 dB | same | above 25 dB |
| 06 Gaussian avatar | PSNR / SSIM on the held-out photo | 27.83 dB / 0.956 | same | above 25 dB / above 0.95 |
| 07 Generation | LVE | **4.68 mm** | 5.59 mm (v3: −16 %) | below 3 mm |
| 07 Generation | Lip-gap correlation | **0.85** | 0.64 (v3: +33 %) | 0.8 or more |
| 07 Generation | MTM; signed offset | **35 ms; −11 ms** | 93 ms (v3: −62 %); +84 ms | below 45 ms; within ±33 ms |
| 07 Generation | Render time | about 1 s per frame (CPU, 256 px) | same | - |

In short: of the gap between a still mouth (5.71 mm) and the best the motion
representation allows (0.81 mm), v3 with its gain closes 35 % (v2: 14 %). On average, mouth timing is now
below what viewers notice. 

To describe how the face moves, we learned 128 controls from real speech recordings (PCA on
VOCASET) instead of using FLAME's 100 ready-made expression controls (the baseline method),
because ours reproduce the lip shapes of speech much better: 0.81 mm lip error against 3.35 mm.

### What changed in v3 (compared with v2)

- **Audio features**: a learned weighted mix of all 13 layers of WavLM base+ instead of the last
  layer of wav2vec 2.0 (`--feature wavlm_mix`). The last layer of wav2vec 2.0 is tuned for
  speech-to-text and has lost much of the timing and articulation detail the mouth needs.
  See [How the audio model works](#how-the-audio-model-works).
- **Seed ensemble**: 5 models trained with different random seeds, with their predictions averaged
  (`--seeds 5`).
- **Timing metric**: mean temporal misalignment (MTM [2], `tinypt/lipsync.py`) is measured in
  steps 4b, 4c and 07.
- **Articulation gain** re-fitted on the validation speakers: 1.31 (v2 needed 1.62, because the
  v3 model already moves the mouth more).
- **Training notebook**: `notebooks/04b_train_kaggle_v3_feature_seed_sweep.ipynb` replaces the
  two v2 training notebooks. The v2 checkpoints were removed from `outputs/` (they are still in
  the git history).

### Audio to motion: v3 against v2

v2's audio model uses the last layer of wav2vec 2.0, as a single model. In the tables
below, the v2 row also shows how much v3 changed each value.

Step 4b, unseen test speakers, no gain:

| Model | Test LVE (mm) | Val LVE (mm) | Jaw-mode correlation | Jaw-motion range vs. recording |
|---|---|---|---|---|
| v2: wav2vec 2.0 last layer | 4.89 (v3: −18 %) | 3.86 (v3: −14 %) | 0.65 (v3: +28 %) | not measured |
| **v3: WavLM layer mix, 5 seeds** | **4.01** | **3.30** | **0.83** | **0.65** |

Step 4c, unseen test speakers, as used by the pipeline (with the fitted gain):

| Model | Gain | LVE (mm) | Lip-gap correlation | Lip-gap variation | MTM (ms) | Signed offset (ms) |
|---|---|---|---|---|---|---|
| v2 | 1.62 | 5.04 (v3: −21 %) | 0.65 (v3: +29 %) | 0.76 (v3: +0.09) | 85 (v3: −56 %) | +35 |
| **v3** | 1.31 | **3.97** | **0.84** | **0.85** | **37** | **+7** |

The v2 row comes from `outputs/flame_pipeline/04c_articulation_v2/`: v2's audio model re-evaluated
with the current step 4c, which adds MTM. Its gain, LVE and correlation match v2's own results
exactly; MTM is 85.4 ms and the signed offset +34.9 ms.

The gain only scales the motion, so it cannot change correlation or timing. It raises lip-gap
variation from 0.47 to 0.76 in v2 and from 0.65 to 0.85 in v3. LVE gets slightly worse in v2
(4.96 → 5.04 mm) but better in v3 (4.09 → 3.97 mm), because the motion it scales is better timed.

Step 07, test clip of 3 sentences of speaker 170809_00138 (10.5 s):

| Model | LVE (mm) | LVE without gain (mm) | Lip-gap correlation | Mean lip gap (mm, recording 23.4) | Lip-gap std (mm, recording 4.51) | MTM (ms) |
|---|---|---|---|---|---|---|
| v2 | 5.59 (v3: −16 %) | 5.74 (v3: −15 %) | 0.64 (v3: +33 %) | 18.8 (v3: +1.2) | 2.88 (v3: +23 %) | 93 (v3: −62 %), offset +84 |
| **v3** | **4.68** | **4.86** | **0.85** | **20.0** | **3.54** | **35**, offset −11 |

The v2 row comes from `outputs/flame_pipeline/07_video_v2/`: the same clip rendered with v2's
audio model and gain (1.62) on the same avatar as v3. Its LVE, correlation and lip gap match v2's
own results exactly. On this clip v2's mouth moves 84 ms after the sound, which viewers notice
(above 45 ms); v3's is 11 ms early.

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

PointTalk [1] moves the lips as a point cloud. Step 03 samples such a cloud from the FLAME mesh and
turns it back into a mesh with Laplacian editing. The pipeline does not need it, because the audio
model predicts the motion of the whole mesh directly.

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
