# KzSL inertial retargeting

Code and sample data for the article

> **Animating Sign Language: Automated Retargeting of Inertial Motion Capture to Virtual Avatars**
> (MDPI *Sensors*, manuscript sensors-4758374).

The pipeline converts Kazakh Sign Language (KzSL) signs recorded with wearable inertial sensors
(Rokoko Smartsuit Pro II and Smartgloves, exported from Rokoko Studio as HumanIK FBX, 60 fps)
into the animation of a Character Creator avatar in Blender. It needs no training and no fitting
of the avatar mesh.

| Stage | Paper | Code |
|---|---|---|
| World-delta transfer of bone rotations relative to the REST poses (WD) | Section 3.2, eq. (1)–(6) | `Pipeline.fk` |
| REST-pose alignment of arm, finger and leg segments (A) | Section 3.3, eq. (7)–(8) | `Pipeline.rest_alignment` |
| Contact correction: hand–hand and hand-near-head wrist targets, smoothing, two-bone IK (C) | Section 3.4, eq. (9)–(10) | `Pipeline.contact_correct` |
| Penetration resolution against head skin, torso clothing and the other hand (N) | Section 3.5, eq. (11) | `Pipeline.resolve_penetration` |
| Trimming, baking, NLA sequence with 45-frame transitions, mouth articulation and blinking, video | Sections 3.2, 3.6 | `src/retarget_nla.py` |

## Repository layout

```
src/kzsl_pipeline.py            stages WD, A, C, N (importable module)
src/retarget_nla.py             command-line pipeline: FBX clips -> baked actions -> NLA sequence -> .blend / MP4
eval/eval_retarget.py           technical evaluation of world-delta transfer, trimming and transitions (Section 5.1)
eval/eval_sign_preservation.py  pose, contact and surface measures for WD, WD+A, WD+A+C, WD+A+C+N (Section 5.2)
eval/fbx_dataset_stats.py       statistics of the FBX dataset without Blender (Section 4)
data/sample/                    10 sample signs (HumanIK FBX, 60 fps), used in the expert comparison;
                                glosses.csv maps file names to Kazakh glosses
data/eval_100_clips_list.txt    the 100 clips of the evaluation sample (random, fixed seed, all 35 sections)
data/fbx_files.csv              per-file statistics of all 1551 clips
results/                        per-clip results of eval_sign_preservation.py on the evaluation sample
study/                          expert comparison (Section 5.3): questionnaire, anonymised responses, summary
```

## Requirements

* Blender **4.5 LTS** (the scripts use the 4.x action / F-curve API).
* `scipy` in Blender's Python: `"<blender>/4.5/python/bin/python3.11" -m pip install scipy`
  (or run the scripts with the `bpy` module from PyPI: `pip install "bpy==4.5.*" scipy`).
* A Blender scene with the target avatar. The scripts expect a Character Creator avatar whose armature
  (`Armature.001` by default) uses HumanIK bone names and was fitted once to the capture skeleton down to
  the wrists, with the skin mesh `CC_Base_Body.001` and the upper-body garment `Tunic`.
  The Character Creator avatar itself cannot be redistributed under the Reallusion licence and is not included.

## Usage

Retarget clips and assemble a sequence (full method WD+A+C+N, mouth articulation, video):

```bash
blender -b scene.blend --python src/retarget_nla.py -- \
    --fbx data/sample/batareya_hik.fbx data/sample/khalyq_hik.fbx \
    --out out.blend --video out.mp4
```

Options: `--stages WD | WD+A | WD+A+C | WD+A+C+N`, `--trans` (transition length, default 45 frames),
`--fpl` (frames per letter of mouth articulation), `--no-lipsync`, `--target`.

Evaluate a sample (Tables 9–11 of the paper):

```bash
blender -b scene.blend --python eval/eval_sign_preservation.py -- \
    --fbx <dataset folder> --list data/eval_100_clips_list.txt --out results/eval
```

Dataset statistics (no Blender needed):

```bash
python3 eval/fbx_dataset_stats.py <dataset folder>
```

## Parameters

| Parameter | Value |
|---|---|
| Edge trimming threshold (sum of rotation changes between frames) | 2 rad |
| Contact thresholds: hand–hand / hand near the head / pinch | 0.15 / 0.35 arm lengths / 0.20 hand lengths |
| Soft weighting of the closest finger, T | 0.03 arm lengths |
| Smoothing of contact-correction offsets, σ | 4 frames |
| Clearance δ, search radius | 4 mm, 8 cm |
| Share of a hand–hand correction per hand | 0.6 |
| Iterations per frame, rounds, damping | 6, 6, 0.7 |
| Smoothing of penetration offsets, σ | 8 frames |

## Results on the evaluation sample

Evaluation sample: 100 clips (55,210 frames), surface checks on every fifth frame (11,083 frames).
Values in brackets are those reported in the paper; the small differences in stages C and N come from
floating-point and implementation details of smoothing and iteration and do not change any conclusion.

| Measure | WD | WD+A | WD+A+C | WD+A+C+N |
|---|---|---|---|---|
| Arm segment direction, ° (median) | 5.9 (5.9) | 0.0 (0.0) | 0.7 (0.8) | 0.9 (1.0) |
| Finger flexion, ° | 4.37 (4.37) | 0.90 (0.90) | 0.90 (0.90) | 0.90 (0.90) |
| Thumb–finger, hand lengths | 0.144 (0.144) | 0.023 (0.023) | 0.023 (0.023) | 0.023 (0.023) |
| Wrist relative to shoulder, arm lengths | 0.056 (0.056) | 0.026 (0.026) | 0.031 (0.032) | 0.035 (0.035) |
| Hand–hand, arm lengths | 0.025 (0.025) | 0.049 (0.049) | 0.024 (0.022) | 0.035 (0.032) |
| Fingertip–head, arm lengths | 0.042 (0.042) | 0.021 (0.021) | 0.017 (0.016) | 0.020 (0.020) |
| Pinch F1 | 0.24 (0.24) | 0.83 (0.83) | 0.83 (0.83) | 0.83 (0.83) |
| Hand–hand F1 | 0.89 (0.89) | 0.87 (0.87) | 0.97 (0.97) | 0.93 (0.94) |
| Hand-near-head F1 | 0.70 (0.70) | 0.92 (0.92) | 0.99 (0.99) | 0.46 (0.44) |
| Frames with penetration, % | 38.6 (38.5) | 21.7 (21.8) | 25.0 (25.4) | 1.7 (1.5) |
| Hand within 2 cm of head skin without penetration, % of near-head frames | 9.7 (9.6) | 7.4 (7.0) | 8.1 (7.8) | 82.8 (83.4) |

Per-clip values: `results/eval100_clips.csv`.

## Data

The full dataset (1551 signs, 227.7 min, one native signer) is available from the corresponding author
on reasonable request. The ten sample clips in `data/sample` are released under CC BY 4.0.

## Licence

Code: MIT. Sample clips: CC BY 4.0.

## Expert comparison

Seven KzSL experts (four interpreters and three native signers who also work as interpreters) compared world-delta transfer with the full method in a blind paired comparison on nine signs (Section 5.3, Table 13). The questionnaire, the anonymised responses and the recomputed summary are in `study/`; see `study/questionnaire.md`.
