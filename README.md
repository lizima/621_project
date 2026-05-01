# Audio-Language Models for Instrument Recognition

Controlled study of audio encoders and tuning strategies on OpenMIC-2018,
with `Qwen2.5-7B-Instruct` as the fixed LLM backbone and a 2-layer MLP connector.

Based on the proposal *"A Training-Strategy-Centric Study of Audio-Language Models
for Instrument Recognition"* (MUMT 621).

## Research questions

- **RQ1 (encoder choice)**: BEATs vs CLAP vs PANNs.
- **RQ2 (tuning strategy)**: frozen vs unfrozen encoder; one-stage vs two-stage tuning.

## Milestones

- **M1**: three encoders × `frozen + one-stage` tuning, no separate
  connector pretraining. Report micro/macro F1 on OpenMIC-2018 `split01_test`.
- **M2**: flip `encoder.freeze` in the YAML — no code change.
- **M2-LR**: same as M2 with `training.encoder_lr_scale: 0.1` (encoder
  LR = 1e-5; head + LoRA stay at 1e-4) to test whether the M2 regression
  is LM-CE-induced or just a uniform-LR artifact.
- **Encoder-only baselines (§6.5)**: each encoder + `mean-pool over T + Linear(D, 20)`
  trained with masked BCE on the same partitions. Two settings — *probe* (frozen
  encoder, head-only) and *FT* (unfrozen encoder, per-group LR). Decouples
  "encoder representation quality" from "audio-LM stack quality."
- **M3 (interface ready)**: prepend an `alignment` stage to `training.stages` —
  no code change in the model, only an alignment-stage trainer hook.

## Layout

```
621_project/
├── README.md                          # this file
├── requirements.txt
├── configs/
│   ├── base.yaml                      # shared defaults (LLM, optim, data, eval)
│   └── exp/
│       ├── m1_{panns,beats,clap}.yaml         # M1: encoder frozen, audio-LM
│       ├── m2_{panns,beats,clap}_unfrozen.yaml # M2: encoder unfrozen, uniform LR
│       ├── m2lr_{panns,beats,clap}_unfrozen.yaml # M2-LR: per-group LR (encoder/10)
│       ├── probe_{panns,beats,clap}.yaml       # §6.5: linear probe (no LLM)
│       └── ft_{panns,beats,clap}.yaml          # §6.5: encoder fine-tune (no LLM)
├── src/
│   ├── data/                          # OpenMIC loader + instruction prompts + collator
│   ├── encoders/                      # AudioEncoder protocol + {panns,beats,clap}
│   ├── connectors/                    # MLP projector
│   ├── models/                        # AudioLM = encoder + connector + Qwen LLM
│   ├── baseline/                      # §6.5: multi-label dataset + linear head
│   ├── training/                      # Trainer; two_stage stub for M3
│   ├── eval/                          # decode → parse → multi-label F1
│   └── utils/                         # config, logging, seed
├── scripts/
│   ├── prepare_openmic.py             # one-shot: CSV → instruction-style JSON
│   ├── train.py                       # audio-LM trainer (M1/M2/M2-LR)
│   ├── evaluate.py                    # audio-LM evaluator
│   └── baseline.py                    # §6.5: probe + FT in one entrypoint
├── third_party/encoders/              # vendored encoder source (not editable installs)
│   ├── audioset_tagging_cnn/          # PANNs
│   ├── beats/
│   └── CLAP/                          # bundled weight: src/laion_clap/630k-audioset-best.pt
├── checkpoints/encoders/
│   ├── BEATs_iter3_plus_AS2M.pt       # 345M
│   └── Cnn14_mAP=0.431.pth            # 313M
├── outputs/<exp_name>/                # per-experiment artefacts
└── openmic-2018/                      # dataset (already downloaded)
```

## Framework choices

| | choice | reason |
|---|---|---|
| Trainer | `transformers.Trainer` + `accelerate` | clean custom-forward path; full HF ecosystem (ckpt, eval, resume, logging) |
| Precision | bf16, no quantization | 8×A100 80GB available; QLoRA would be a confounding variable |
| LLM tuning | PEFT LoRA (r=16, q/k/v/o + gate/up/down) | fits 3 milestones × 3 encoders comfortably |
| Connector | full-parameter MLP (2 layers, GELU) | always trainable across all stages |
| Multi-modal | LLaVA-style: replace `<audio>` token's `inputs_embeds` with connector output | standard, supports both alignment and downstream stages with one forward |
| Multi-GPU | `accelerate launch --multi_gpu` (DDP) | 7B + LoRA does not need ZeRO/FSDP |
| Configs | YAML via OmegaConf, `merge(base, exp)` | swap encoder/freezing/stages without code edits |

## Implementation roadmap

| step | deliverable | gate |
|---|---|---|
| 1 | dir skeleton, `requirements.txt`, `configs/base.yaml`, `configs/exp/m1_*.yaml` | `pip install -r` succeeds |
| 2 | `data/openmic.py` + `scripts/prepare_openmic.py` | sample row + label histogram printed |
| 3 | `encoders/{base,panns,beats,clap}.py` + `factory.py` | each encoder loads ckpt and produces `(B, T, D)` |
| 4 | `models/audio_lm.py` (Qwen + MLP + audio-token replacement) | one forward+backward on a tiny batch, loss finite |
| 5 | `training/trainer.py` | overfit on 100 samples, train loss → 0 |
| 6 | `eval/{decode,metrics,openmic_eval}.py` | baseline F1 reported (not trained) |
| 7 | M1 full runs: PANNs, BEATs, CLAP | comparison table of micro/macro F1 |
| 8 | (M2) flip `encoder.freeze: false` | re-run, re-table |
| 9 | (M3) `training.stages: [alignment, downstream]` + alignment data | re-run, re-table |
| 10 | §6.5 baseline: `scripts/baseline.py` + `probe_*` / `ft_*` configs | probe + FT F1 alongside M1/M2/M2-LR |

## Open decisions (already settled with user)

- LLM tuning: **LoRA**, not full SFT.
- Multi-label threshold: `relevance ≥ 0.5` is positive (OpenMIC convention).
- Internal eval first (OpenMIC `split01_test`); CMI-Bench wired in after M1 is solid.

## Running

```bash
# data prep, once
python scripts/prepare_openmic.py

# M1 train per encoder (single GPU, no DDP needed for 7B + LoRA)
CUDA_VISIBLE_DEVICES=N python scripts/train.py --config configs/exp/m1_panns.yaml
CUDA_VISIBLE_DEVICES=N python scripts/train.py --config configs/exp/m1_beats.yaml
CUDA_VISIBLE_DEVICES=N python scripts/train.py --config configs/exp/m1_clap.yaml

# Trainer ckpt → final_adapter format (LoRA + connector + tokenizer)
python scripts/finalize_adapter.py --config configs/exp/m1_<enc>.yaml \
  --checkpoint outputs/m1_<enc>/checkpoint-1839 \
  --output     outputs/m1_<enc>/final_adapter

# Eval on OpenMIC split01_test
CUDA_VISIBLE_DEVICES=N python scripts/evaluate.py \
  --config configs/exp/m1_<enc>.yaml \
  --adapter outputs/m1_<enc>/final_adapter \
  --batch 4
```

For sanity-checking the pipeline on a tiny subset first:
```bash
python scripts/train.py --config configs/exp/m1_panns.yaml --mini 100 --epochs 5
```

### §6.5 encoder-only baselines (no LLM)

Linear probe (frozen encoder + Linear(D, 20)) and encoder-finetune
(unfrozen encoder, per-group LR) share one entrypoint:

```bash
# linear probe — frozen encoder
CUDA_VISIBLE_DEVICES=N python scripts/baseline.py --config configs/exp/probe_panns.yaml
CUDA_VISIBLE_DEVICES=N python scripts/baseline.py --config configs/exp/probe_beats.yaml
CUDA_VISIBLE_DEVICES=N python scripts/baseline.py --config configs/exp/probe_clap.yaml

# encoder fine-tune — unfrozen, encoder LR = head LR / 10
CUDA_VISIBLE_DEVICES=N python scripts/baseline.py --config configs/exp/ft_panns.yaml
CUDA_VISIBLE_DEVICES=N python scripts/baseline.py --config configs/exp/ft_beats.yaml
CUDA_VISIBLE_DEVICES=N python scripts/baseline.py --config configs/exp/ft_clap.yaml

# second seed
CUDA_VISIBLE_DEVICES=N python scripts/baseline.py --config configs/exp/probe_beats.yaml --seed 43
```

Train + final test eval happen in the same script. Per-experiment outputs
under `outputs/<exp_name>[<_seed{N}>]/`:
- `baseline_state.pt` — head weights + (FT only) tuned encoder weights + per-epoch val history
- `predictions.json`, `metrics.json` — same schema as the audio-LM `final_adapter/eval/*.json`

## M1 results (RQ1: encoder choice — frozen, one-stage)

OpenMIC-2018 split01_test, 5085 samples, 10522 annotated (sample, instrument) pairs.

| Encoder | params (M) | sr (kHz) | T at 10 s | micro F1 | macro F1 |
|---------|-----------:|---------:|----------:|---------:|---------:|
| **BEATs** (self-supervised, iter3+ AS2M)  | 90.3 | 16  | 496  | **0.7682** | **0.7352** |
| CLAP   (language-supervised, HTSAT-tiny)  | 31.3 | 48  | 1024 | 0.7505 | 0.7104 |
| PANNs  (supervised, Cnn14 AudioSet)       | 81.8 | 32  | 31   | 0.7214 | 0.6715 |

Ranking: **BEATs > CLAP > PANNs** on every aggregate metric. Recall is
the differentiator (P ≈ 0.80 across all three; R = 0.74 / 0.70 / 0.65).

Per-class wins: BEATs leads 13/20 classes, CLAP leads 4 (guitar, drums,
cello, organ), PANNs leads 3 (piano, trombone, banjo).
PANNs' catastrophic classes: clarinet 0.23, drums 0.44, bass 0.47,
ukulele 0.47 (timbre-ambiguous / transient-heavy).

See `PROGRESS.md` for detailed per-class breakdown and training curves.
