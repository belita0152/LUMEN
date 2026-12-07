# LUMEN: pediatric respiratory sound classification by matching time-frequency resolution to sound type

## Abstract

청진은 소아 호흡기 질환의 첫 검사이며, 이상 호흡음은 종류마다 시사하는 병변이 달라 진단 결정의 근거가 된다.  현재 분류 모델은 단일 시간–주파수 해상도를 사용하고 주로 벤치마크 종합 점수로 평가되어, 클래스별 성능과 외부 성능이 충분히 검증되지 않고 있다. 이를 해결하기 위해 우리는 깨끗한 참조 녹음 없이 학습하는 denoising U-Net과 호흡음 유형에 맞춘 세 가지 시간–주파수 해상도를 결합한 LUMEN을 제안한다. LUMEN은 서울대학교어린이병원의 5,628개 호흡 주기로 개발하였고, 보라매병원의 3,327개 호흡 주기로 외부 검증하였으며, ICBHI 2017에서 평가하였다. LUMEN은 내부 평가의 macro AUROC(0.880), macro AUPRC(0.559), ICBHI score(72.5%)가 모든 baseline보다 유의하게 높았고 보정 오차가 가장 낮았다. 외부 검증에서는 5개 지표 중 4개에서 가장 높았고, benchmark에서는 ICBHI score가 가장 높았다. 모든 클래스에 맞는 단일 창 길이는 없었으며, 이는 여러 해상도가 상호 보완적임을 시사한다. 이를 통해 LUMEN은 호흡음만으로 여러 이상음 종류에 걸쳐 판별력 있고 잘 보정된 예측을 제공하여, 소아 디지털 청진에 활용될 수 있다.


## Overview

```
waveform (10 s, 16 kHz)
  └─ Denoising U-Net  ──────────────►  reconstruction loss (L1 + multi-resolution STFT)
       └─ RMS re-normalisation
            ├─ tonal view      128 ms window ─┐
            ├─ transient view   32 ms window ─┼─ shared AST encoder (AudioSet-pretrained DeiT-B)
            └─ square view      25 ms window ─┘   per-view patch stride / patch projection / position embedding
                 └─ per-view tail: 1x1 conv → frequency merge → temporal conv → attentive statistics pooling
                      └─ concatenate → MLP head → class logits  ──►  cross-entropy loss
```

| View      | Analysis window | Patch stride (freq × time) | Token grid (freq × time) | Emphasis             |
|-----------|-----------------|----------------------------|--------------------------|----------------------|
| tonal     | 128 ms          | 8 × 16                     | 15 × 64                  | frequency resolution |
| transient | 32 ms           | 16 × 8                     | 8 × 127                  | time resolution      |
| square    | 25 ms           | 16 × 16                    | 8 × 64                   | AST default          |

All views use 128 mel bins, a 10 ms hop and 16 × 16 patches. Each view has its
own patch projection and position embedding, both initialised from the same
AudioSet-pretrained AST weights; the transformer blocks are shared.

During training, background noise taken from the training recordings is mixed
into the input at 0–15 dB SNR. The denoiser learns to reconstruct the clean
waveform and the classifier is trained on the denoised signal, end to end.

## Repository layout

```
├── lumen/
│   ├── models/
│   │   ├── dunet.py                # Denoising U-Net
│   │   ├── fbank.py                # batched, differentiable Kaldi log-mel front-end
│   │   ├── ast.py                  # AST encoder with per-view stride / projection / position embedding
│   │   ├── pooling.py              # view tails (attentive statistics pooling) and MLP head
│   │   └── lumen.py                # LUMEN model and LumenConfig
│   ├── data/
│   │   ├── snuch.py                # SNUCH segment dataset (5 classes)
│   │   ├── icbhi.py                # ICBHI 2017 manifest and dataset (4 classes)
│   │   ├── splits.py               # fold manifest and balanced train/validation split
│   │   ├── noise_bank.py           # noise bank loader and fold checks
│   │   ├── noise_extraction.py     # background-clip extraction shared by the bank builders
│   │   └── audio.py                # waveform loading, RMS normalisation, repeat padding
│   ├── losses.py                   # classification + reconstruction loss
│   ├── metrics.py                  # macro metrics, ICBHI score, AUROC / AUPRC, report tables
│   ├── operating_point.py          # validation-tuned per-class decision bias
│   ├── optim.py                    # parameter groups and cosine schedule
│   ├── signal.py                   # noise mixing at a given SNR, SI-SDR
│   ├── trainer.py                  # training / evaluation loop
│   └── cli.py                      # shared command-line options
├── scripts/
│   ├── train_snuch.py              # train / evaluate on SNUCH
│   ├── train_icbhi.py              # train / evaluate on ICBHI 2017
│   ├── prepare_icbhi.py            # ICBHI raw data → manifest + 10 s segments
│   ├── build_noise_bank_snuch.py   # noise bank from SNUCH training recordings
│   └── build_noise_bank_icbhi.py   # noise bank from ICBHI training recordings
├── tests/
│   ├── test_model.py               # model shapes, checkpoint key layout, fbank vs torchaudio
│   └── test_pipeline.py            # splits, labels, metrics, operating point
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Installation

```bash
git clone <this repository>
cd LUMEN
pip install -e .            # or: pip install -r requirements.txt
```

Python ≥ 3.9 and PyTorch ≥ 2.0 are required.

### Pretrained AST weights

LUMEN starts from the AudioSet-pretrained Audio Spectrogram Transformer with
patch stride 16 (`audioset_16_16_0.4422.pth`). Download it from the
[AST repository](https://github.com/YuanGongND/ast) (section "Pretrained
Models") and place it at

```
pretrained/audioset_16_16_0.4422.pth
```

or pass another location with `--ast_pretrained`. `--ast_pretrained none`
trains the encoder from random initialisation.

## Data

Both datasets are used as 10-second, 16 kHz, mono segments: one respiratory
cycle per file, repeated until it fills 10 s.

### ICBHI 2017

Download the [ICBHI 2017 Respiratory Sound Database](https://bhichallenge.med.auth.gr/ICBHI_2017_Challenge)
so that one folder holds `ICBHI_final_database/` and `train_test.txt`, then:

```bash
python scripts/prepare_icbhi.py --icbhi_root /path/to/ICBHI      # manifest + 10 s segments → data/icbhi
python scripts/build_noise_bank_icbhi.py --fold 1                # noise bank of the official split
python scripts/build_noise_bank_icbhi.py --fold 2                # noise bank of the patient-disjoint split
```

Labels are rebuilt from the annotation files (crackle / wheeze flags):
Normal, Crackle, Wheeze, Both. `--fold 1` is the official 60/40 split;
`--fold 2` is a patient-disjoint re-split.

### SNUCH

The SNUCH paediatric lung-sound dataset (Normal, Stridor, Rhonchi, Wheezing,
Crackle) is not publicly available. The loader expects:

```
data/snuch/
  10s_repeat/**/<sample_id>_c<cycle_idx>_<label>.wav    10 s segments
  labels/<sample_id> - <annotator>.xlsx                 one workbook per recording, one row per cycle
  wav/**/<sample_id>.wav                                full recordings (noise bank only)
  split_manifest.csv                                    columns: fold, sample_id, split (train / test)
```

`sample_id` identifies a recording. Labels are read from the workbook; cycles
labelled None / Unknown or carrying several labels are dropped. Build one noise
bank per fold before training:

```bash
python scripts/build_noise_bank_snuch.py --fold 1
```

Every path can be set individually; see `--help` of each script.

## Training

```bash
# SNUCH, five outer splits
for fold in 1 2 3 4 5; do
    python scripts/train_snuch.py --fold $fold --gpus 0,1
done

# ICBHI 2017
python scripts/train_icbhi.py --fold 1 --gpus 0,1     # official 60/40 split
python scripts/train_icbhi.py --fold 2 --gpus 0,1     # patient-disjoint split
```

The defaults are the settings used in the paper: 20 epochs, AdamW, learning
rate 1e-4 (2e-5 for the AST encoder), weight decay 1e-4, cosine schedule,
gradient clipping at 5, full precision. SNUCH uses batch size 32 and
class-weighted cross-entropy; ICBHI uses batch size 16 without class weights.

**Protocol.** The outer train recordings of a fold are split 5:1 into train and
validation by recording, balanced over classes, which gives train / validation
/ test = 5:1:4. The checkpoint with the best validation ICBHI score is kept
and the test split is evaluated once with it.

Ablations: `--views tonal,square` (drop a view), `--no_denoise` (no Denoising
U-Net), `--ast_pretrained none` (no pretraining).

### Outputs

Written to `runs/<dataset>/fold<FOLD>/` (change with `--save_dir`,
`--model_name`):

| File                                   | Content                                                     |
|----------------------------------------|-------------------------------------------------------------|
| `lumen_best.pt`                        | best checkpoint (`model` state dict, `args`, epoch)         |
| `lumen_metrics.csv`                    | per-epoch training and validation metrics                   |
| `lumen_final_table.csv`                | test metrics, overall and per class                         |
| `lumen_best_scores.npz`                | test probabilities and labels                               |
| `lumen_best_val_scores.npz`            | validation probabilities and labels                         |
| `lumen_calibrated_final_table.csv`     | test metrics with the validation-tuned decision bias        |
| `lumen_calibrated_bias.json`           | the per-class bias                                          |
| `split_5_1_4.csv`, `split_5_1_4_summary.csv` | recordings and class counts of each split             |

Reported metrics: macro AUROC / AUPRC, macro F1, macro sensitivity /
specificity, and the ICBHI sensitivity, specificity and score.

### Evaluating a trained checkpoint

```bash
python scripts/train_snuch.py --fold 1 --eval_only \
    --save_dir runs/snuch/fold1 --model_name lumen
```

`--eval_only` reads `<save_dir>/<model_name>_best.pt` and repeats the
validation and test evaluation.

### Using the model directly

```python
import torch
from lumen import LUMEN, LumenConfig

model = LUMEN(LumenConfig(num_classes=5))
checkpoint = torch.load("runs/snuch/fold1/lumen_best.pt", map_location="cpu", weights_only=True)
model.load_state_dict(checkpoint["model"])
model.eval()

waveform = torch.randn(1, 1, 160000)          # [batch, 1, samples], 10 s at 16 kHz, RMS-normalised
with torch.no_grad():
    denoised, logits = model(waveform)
```

## Acknowledgements

- [AST: Audio Spectrogram Transformer](https://github.com/YuanGongND/ast) for the pretrained encoder.
- [ICBHI 2017 Respiratory Sound Database](https://bhichallenge.med.auth.gr/ICBHI_2017_Challenge).

