# Progress log

> Per-session running log. Update at the end of every step or whenever
> a non-obvious decision is made. README.md = the static project plan;
> this file = "where are we right now".

---

## Project meta

- **Project root**: `/datapool/data3/storage/ruihan/debug/621_project`
- **Reference proposal**: `proposal.pdf` (parent dir; MUMT 621 final project)
- **Conda env**: `mumt621` (micromamba)
  - Path: `/datapool/data3/storage/ruihan/micromamba/envs/mumt621`
  - Activate: `micromamba activate mumt621`
  - Per-cmd: `micromamba run -n mumt621 <cmd>`
  - Python 3.10.20, env size ≈ 7.6 GB
- **Hardware**: 8× NVIDIA A100 80GB PCIe (CUDA driver 12.8). GPU0 partially
  used by another process; GPU1-7 essentially free.

### Pinned package versions in `mumt621`
- torch 2.11.0+cu128 / torchaudio 2.11.0+cu128 / torchvision 0.26.0+cu128
- transformers 5.7.0 (note: 5.x major version — some 4.x-style API names changed)
- peft 0.19.1 / accelerate 1.13.0 / datasets 4.8.5
- librosa 0.11.0 / soundfile 0.13.1 / torchlibrosa 0.1.0
- omegaconf 2.3.0 / scikit-learn 1.7.2

### Install commands actually used (record for reproducibility)
```bash
# 1. create env
micromamba create -n mumt621 python=3.10 -c conda-forge -y

# 2. base deps from Tsinghua PyPI mirror (fast)
micromamba run -n mumt621 pip install -i https://pypi.tuna.tsinghua.edu.cn/simple/ -r requirements.txt

# 3. force torch + torchaudio cu128 (PyPI default would pull cu130 incompatible
#    with this driver). Aliyun mirror has the cu128 wheels:
micromamba run -n mumt621 pip uninstall -y torch torchaudio triton \
  cuda-toolkit cuda-bindings cuda-pathfinder \
  nvidia-cublas nvidia-cuda-cupti nvidia-cuda-nvrtc nvidia-cuda-runtime \
  nvidia-cudnn-cu13 nvidia-cufft nvidia-cufile nvidia-curand \
  nvidia-cusolver nvidia-cusparse nvidia-cusparselt-cu13 \
  nvidia-nccl-cu13 nvidia-nvjitlink nvidia-nvshmem-cu13 nvidia-nvtx
micromamba run -n mumt621 pip install \
  --extra-index-url https://pypi.tuna.tsinghua.edu.cn/simple/ \
  "https://mirrors.aliyun.com/pytorch-wheels/cu128/torch-2.11.0+cu128-cp310-cp310-manylinux_2_28_x86_64.whl" \
  "https://mirrors.aliyun.com/pytorch-wheels/cu128/torchaudio-2.11.0+cu128-cp310-cp310-manylinux_2_28_x86_64.whl"

# 4. extras CLAP needs but were missed initially
micromamba run -n mumt621 pip install \
  "https://mirrors.aliyun.com/pytorch-wheels/cu128/torchvision-0.26.0+cu128-cp310-cp310-manylinux_2_28_x86_64.whl"
micromamba run -n mumt621 pip install -i https://pypi.tuna.tsinghua.edu.cn/simple/ wget
```

### Mirror notes
- Tsinghua **PyPI** (`https://pypi.tuna.tsinghua.edu.cn/simple/`) — fast, use for
  generic Python packages.
- Tsinghua **pytorch-wheels** mirror — broken/404'd at time of setup.
- **Aliyun pytorch-wheels** (`https://mirrors.aliyun.com/pytorch-wheels/cu128/`) —
  works, has all `+cu128` wheels (torch, torchaudio, torchvision).
- `download.pytorch.org` direct CDN — abandoned: ≈130 KB/s, would take hours.
- HuggingFace Hub: reachable; RoBERTa tokenizer auto-downloaded by CLAP on
  first run and cached locally — no further network calls needed.

---

## Roadmap

| Step | Description | Status |
|------|-------------|--------|
| 1 | Skeleton, requirements, configs | ✅ Done |
| 2 | OpenMIC data prep → instruction JSON | ✅ Done |
| 3 | Three encoder wrappers + sanity test | ✅ Done |
| 4 | Connector (MLP) + AudioLM (encoder → MLP → Qwen) | ✅ Done |
| 5 | Trainer: HF Trainer + LoRA + accelerate launcher | ✅ Done |
| 6 | Eval: generate → parse → micro/macro F1 on OpenMIC test | ✅ Done |
| 7 | M1 full runs (PANNs, BEATs, CLAP) | ✅ Done |
| 8 (M2) | Flip `encoder.freeze=false`, re-run | ✅ Done |
| 9 | M2-LR (encoder LR scaled to 1e-5) + 2nd-seed N=2 noise floor | ✅ Done |
| 10 (M3) | Add `alignment` stage to `training.stages` | ☐ |

---

## Step 1 — Skeleton ✅

Created on top of the existing `621_project/` (which only had
`openmic-2018/` at start).

```
621_project/
├── README.md                     # static plan / what each piece does
├── PROGRESS.md                   # this file
├── requirements.txt              # base + CLAP extras + torchvision + wget
├── .gitignore                    # outputs/, *.pt, etc.
├── configs/
│   ├── base.yaml                 # shared: LLM/connector/data/training/eval
│   └── exp/
│       ├── m1_panns.yaml
│       ├── m1_beats.yaml
│       └── m1_clap.yaml
├── src/                          # 7 packages, all with __init__.py
│   ├── data/  encoders/  connectors/  models/  training/  eval/  utils/
├── scripts/                      # entrypoints
├── third_party/encoders/         # vendored encoder source code
│   ├── audioset_tagging_cnn/     # 6.4 MB  PANNs
│   ├── beats/                    # 1.2 MB  BEATs
│   └── CLAP/                     # 1.8 GB  laion_clap (incl. 630k-audioset-best.pt)
├── checkpoints/encoders/
│   ├── BEATs_iter3_plus_AS2M.pt  # 345 MB
│   └── Cnn14_mAP=0.431.pth       # 313 MB
├── outputs/                      # per-run artefacts (empty for now)
└── openmic-2018/                 # dataset, already present at start
```

### Key configuration choices (in `configs/base.yaml`)
- LLM: `Qwen/Qwen2.5-7B-Instruct`, bf16, sdpa, **LoRA** (r=16; q/k/v/o + gate/up/down)
- Connector: 2-layer MLP, GELU, output dim = 4096 (matches Qwen 7B hidden_size)
- Audio placeholder token: `<|audio|>` (added as additional special token)
- Data: split01, `relevance ≥ 0.5` is positive, 5% val carved from train
- Training: 3 epochs, bs=4 × grad_accum=4, lr=1e-4, cosine, gradient_checkpointing on
- `training.stages: [downstream]` — M3 just changes this to `[alignment, downstream]`

---

## Step 2 — Data prep ✅

Code:
- `src/data/openmic.py` — readers: `load_class_map`, `load_aggregated_labels`,
  `load_partition`, `audio_path_for`
- `src/data/prompts.py` — `build_instruction`, `build_response`,
  `parse_response` (robust to quotes/punct/case/separators)
- `scripts/prepare_openmic.py` — orchestrator

Output (under `data/prepared/`):

| split | size | composition |
|---|---:|---|
| train | 9 797 | split01_train (14 915) − no-positive samples (4 603) − val (515) |
| val   |   515 | 5 % carved from train |
| test  | 5 085 | split01_test, full (eval will mask to annotated pairs) |

Each record: `{sample_key, audio_path, annotated_instruments, positive_instruments, instruction, response}`.

### Important data semantics
- OpenMIC labels are **partial**. Each sample has only 3-5 annotated
  (sample, instrument) pairs out of 20 possible. Pairs not in the CSV are
  **unknown**, NOT negative.
- During training: drop samples with 0 positives (≈30 % of train).
- During eval: keep all test samples; metrics will only score on the
  annotated pairs (mask out unknowns) — implemented later in Step 6.

### Run
```bash
micromamba run -n mumt621 python scripts/prepare_openmic.py
# (idempotent; rewrites data/prepared/{train,val,test}.json)
```

---

## Step 3 — Encoders ✅

Code (each subclasses `src.encoders.base.AudioEncoder`):
- `src/encoders/base.py` — abstract base: `forward(wave, attn_mask) → (B, T, D)`,
  `freeze()`, `unfreeze()`, class attrs `name / sample_rate / output_dim`
- `src/encoders/panns.py` — `PANNsEncoder`: re-runs `Cnn14.forward` up to
  `conv_block6` + mean-over-freq; loaded via vendored `models.Cnn14`
- `src/encoders/beats.py` — `BEATsEncoder`: vendored `BEATs` + `BEATsConfig`,
  `predictor` set to None so `extract_features` returns hidden states
- `src/encoders/clap.py` — `CLAPEncoder`: vendored `laion_clap.CLAP_Module`,
  loaded with `device='cpu'`, then keep only `audio_branch` and drop the
  text branch / projections to save memory; output uses
  `audio_branch(...)['fine_grained_embedding']`
- `src/encoders/factory.py` — `build_encoder(cfg, project_root)`; registry
  pattern; honours `cfg.encoder.freeze`

Sanity test: `scripts/test_encoders.py`. Runs all 3 with batch=2 on a real
OpenMIC clip.

| Encoder | params (M) | sr (Hz) | T at 10 s | D | load (s) | fwd (ms, B=2) |
|---|---:|---:|---:|---:|---:|---:|
| BEATs (iter3+ AS2M) | 90.3 | 16 000 | 496 | 768 | 5.9 | 5830 |
| CLAP (HTSAT-tiny + 630k-audioset) | 31.3 | 48 000 | **1024 (fixed)** | 768 | 64.4 | 771 |
| PANNs (Cnn14) | 81.8 | 32 000 | 31 | 2048 | 2.3 | 413 |

### Important encoder semantics
- **CLAP T=1024 is a constant** — HTSAT internally reshapes `wav2img` to a
  fixed grid regardless of input duration. The other two scale linearly
  with audio length.
- Step 4 must consider this: 1024 audio tokens + prompt + response can
  blow past `max_seq_length=1024` in `base.yaml`. The MLP connector should
  expose an optional pooling/downsampling knob, or we raise `max_seq_length`
  for CLAP runs only.
- All three return finite tensors with reasonable mean/std; load is
  reproducible from local checkpoints, no internet needed (RoBERTa
  tokenizer is the only HF download, cached after first run).

### Run
```bash
# all three:
micromamba run -n mumt621 python scripts/test_encoders.py
# one encoder:
micromamba run -n mumt621 python scripts/test_encoders.py --config configs/exp/m1_beats.yaml
```

---

## Pitfalls already hit (and how they were resolved)

| # | Symptom | Cause | Fix |
|---|---------|-------|-----|
| 1 | torch + cu121 wheel from PyTorch CDN crawls at 130 KB/s | PyTorch official CDN is slow from CN | Switch to Tsinghua PyPI for generic packages, **Aliyun** pytorch-wheels mirror for `+cu128` wheels |
| 2 | First install pulled `torch 2.11.0+cu130` → `cuda_available=False` | PyPI default torch is cu130, but driver is 12.8 (cu13 binaries don't run on cu12 driver) | Force `+cu128` wheels via Aliyun mirror; explicit URLs for `torch`, `torchaudio`, later `torchvision` |
| 3 | `torchaudio.load(...)` raises `ModuleNotFoundError: torchcodec` | torchaudio 2.11 deprecated sox in favour of torchcodec | Use `librosa.load(path, sr=target_sr, mono=True)` everywhere |
| 4 | `from torchvision.ops.misc import FrozenBatchNorm2d` fails | CLAP source imports torchvision; we hadn't installed it | Install `torchvision==0.26.0+cu128` from Aliyun |
| 5 | `import wget` fails inside CLAP source | Missing pip dep listed in CLAP's pyproject but not in our requirements.txt | `pip install wget`; also added to `requirements.txt` |
| 6 | `transformers` jumped from 4.x → 5.7.0 | `>=4.45` allowed major upgrade | Left as 5.7.0 for now; some 4.x API names (e.g. `evaluation_strategy` → `eval_strategy`) need watching when writing the Trainer in Step 5 |

---

## Open decisions still pending

- **CLAP audio tokens** (T=1024) vs `max_seq_length=1024`: pool inside the
  connector? Raise max_seq_length only for CLAP? Decision needed before/during Step 4.
- **CMI-Bench evaluation** vs OpenMIC `split01_test` only: agreed to do
  internal OpenMIC F1 first; CMI-Bench wired in later. Not blocking M1.

---

## Step 4 — AudioLM model ⏳ In progress

### Subtasks (tick as we go)
- [x] 4a. `src/connectors/mlp.py` — 2-layer MLP, optional time-pooling ✅
- [x] 4b. `src/models/audio_lm.py` — Qwen + `<|audio|>` token + LLaVA-style splice ✅
- [x] 4c. PEFT LoRA on Qwen ✅
- [x] 4d. `scripts/test_audio_lm.py` — mock batch, forward+backward, grad-flow check ✅
- [x] 4e. Verified trainable param tally: only connector + LoRA, base LLM frozen ✅

### Decisions made for this step
- **CLAP T=1024 sequence length**: handle in the *connector* with an
  optional `pool: {none,mean,conv1d}` + `pool_stride`. Default `none` for
  PANNs/BEATs; CLAP exp yaml will set `connector.pool=conv1d, pool_stride=4`
  (1024 → 256 audio tokens) to fit `max_seq_length=1024`.
- **Qwen download**: check HF cache first; if missing, set
  `HF_ENDPOINT=https://hf-mirror.com` for the download and pin the local
  cache via `HF_HOME=...` so subsequent runs don't re-resolve.
- **Audio placeholder injection**: LLaVA-style. The user prompt contains
  exactly one `<|audio|>` token; in `forward`, look up its position per
  sample and replace that single embedding with `T_audio` connector
  outputs, expanding the sequence by `T_audio - 1`. Labels and
  attention_mask expanded the same way (audio tokens get `label=-100`).

### Step 4 running notes
*(updated as I work — read top-to-bottom)*

- **Qwen2.5-7B-Instruct already cached** at
  `/datapool/data2/home/ruihan/.cache/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct/`
  (15 GB, all 4 safetensors shards present). No download needed.
  Reachable from inside the env without setting `HF_HOME`.
- **4a passed**: connector unit-tested in 4 configurations
  (PANNs / BEATs / CLAP-conv1d-s4 / CLAP-mean-s4), shapes match.
  Param counts: 25M / 20M / 22M (the connector is small relative to the
  encoder and the LoRA additions).
- **PITFALL 7**: I had `connector.hidden_dim=4096` (wrong — that's Llama-3-8B).
  Qwen2.5-7B-Instruct's `hidden_size=3584`. Fixed in `configs/base.yaml`,
  added a runtime cross-check in `AudioLM.__init__` so future mismatches
  fail fast.
- **4b/4c passed (PANNs)**: AudioLM forward+backward end-to-end.
    - trainable params: encoder=0, connector=20.2M, lora=40.4M, llm_base=0,
      embedding=0 → total 60.6M (≈ 0.86% of 7B).
    - forward 4.8s on cuda:1 (cold), backward 0.2s, peak GPU 20.4 GB
      (B=2, seq ≈ 152 + 31 audio = 183 tokens).
    - loss = 5.85 (finite, in expected order of magnitude for an
      untrained model).
    - grad lands only on connector (4 grads = 2 Linear × {W,b}) and LoRA
      (392 grads = 28 layers × 7 target modules × 2 {lora_A, lora_B}).
- **4d passed (BEATs)** on cuda:1:
    - trainable: connector 15.6M + lora 40.4M = 56.0M
    - forward 6.5s, backward 0.17s, peak GPU **31.9 GB**
      (B=2, seq ≈ 152 + 496 audio = 648 tokens; ≈ 1.6× PANNs)
    - loss = 4.30, grad flow identical to PANNs (4/392).
- **4d passed (CLAP)** on cuda:2 (parallel run):
    - trainable: connector 15.6M + lora 40.4M = 56.0M
    - forward 1.8s, backward 0.29s, peak GPU **44.6 GB**
      (B=2, seq ≈ 152 + 1024 audio = 1176 tokens, biggest of the three).
    - loss = 4.23, grad flow identical (4/392).
    - **Memory note for Step 5**: with B=2 and no pool, CLAP already eats
      45 GB. Per-device batch 4 + grad_checkpointing should still fit on
      80 GB. If it doesn't, set `connector.pool=conv1d, pool_stride=4` in
      `m1_clap.yaml` to drop the audio token count from 1024 → 256.

## Step 5 — Trainer ⏳ In progress

User decision: stick with **on-the-fly** encoder forward (no pre-extract);
proceed with the original plan — wire up Trainer, run a tiny overfit
sanity (≈100 samples × a few epochs), then move on. Full M1 training is
Step 7.

### Subtasks
- [x] 5a. `src/data/instr_dataset.py` — Dataset reading prepared JSON ✅
- [x] 5b. `src/data/collate.py` — chat-template + audio batching collator ✅
- [x] 5c. `src/training/trainer.py` — `build_trainer` helper (HF Trainer + LoRA-aware) ✅
- [x] 5d. `scripts/train.py` — entry point (with `--mini N` for tiny overfit) ✅
- [x] 5e. Tiny overfit on 100 samples (PANNs) — loss 1.09 → 0.5–0.9 ✅
- [x] 5f. Quick smoke on BEATs and CLAP — both pipelines run; CLAP needs care ✅

### Step 5 running notes

- **GPU situation**: the local node's 8 A100s got fully booked by another
  job mid-Step-5 (each card down to ~10 GB free → first PANNs tiny overfit
  attempt OOM'd at `model.to(cuda:1)`).
- **Cluster**: user pointed me to **node b25** (192.168.2.49), where
  GPUs 1/2/3 are essentially free (~81 GB each).
- **Remote run pattern** (no need for `tpt`'s interactive shell):
  ```bash
  ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
      192.168.2.49 \
      "cd /datapool/data3/storage/ruihan/debug/621_project && \
       /datapool/data3/storage/ruihan/micromamba/envs/mumt621/bin/python \
       scripts/train.py --config configs/exp/m1_panns.yaml --mini 100 \
       --epochs 5 --device cuda:1"
  ```
  `/datapool/...` is shared NFS, so the project, dataset, env, and HF
  cache are all visible on b25 without rsync.
- For training runs that survive ssh disconnection: prefix with
  `nohup ... &> outputs/<exp>/run.log &` and let ssh return immediately.

### Pitfalls hit while wiring up Step 5

| # | Symptom | Fix |
|---|---------|-----|
| 8 | HF Trainer's `_move_model_to_device` ignores my `--device` arg and forces `cuda:0` | Use `CUDA_VISIBLE_DEVICES=N` instead of `--device cuda:N`; this remaps the physical GPU to the process's `cuda:0`. |
| 9 | `AttributeError: 'AudioLM' object has no attribute 'gradient_checkpointing_enable'` (HF Trainer calls it when `args.gradient_checkpointing=True`) | Added forwarder methods on `AudioLM` that delegate to `self.llm.gradient_checkpointing_enable()` plus `enable_input_require_grads()` (PEFT+GC needs the latter). |
| 10 | Saving full state to `safetensors` failed with non-contiguous PANNs STFT weight | mini overfit doesn't actually need to save anything mid-training — added `save_strategy: no` knob to the YAML and turn it on automatically in `--mini`. End-of-run save uses `model.llm.save_pretrained` (PEFT-only, no encoder) + `torch.save(connector.state_dict())` so the encoder STFT weight is never serialized. Permanent fix for non-mini runs deferred until first full training: at minimum, exclude `encoder.*` keys from `Trainer._save`, or add a `state_dict()` override on `AudioLM` that drops them. |

### 5e PANNs tiny overfit — final result (b25, GPU1, CUDA_VISIBLE_DEVICES=1)
```
data: 100 train, 16 val
optim: 5 epochs × 25 steps/epoch = 125 steps; per_device_batch=4, grad_accum=1
loss trend (logging_steps=1):
    step 1     1.085  (matches sanity-test untrained loss)
    step 25    ~1.0
    step 50    ~0.85
    step 75    ~0.75
    step 100   ~0.7
    step 125   ~0.5–0.9 (noisy but trending lower)
runtime: 80.8 s
saved: outputs/m1_panns_mini/final_adapter/{lora/, connector.pt, tokenizer/}
```
This proves: dataset → collator → encoder → connector → LoRA-Qwen forward,
plus backward + optimizer step + gradient checkpointing + save, all wire
together. Loss dropping confirms gradients reach the trainable params and
the chat-template / label-masking is sane (the assistant span is
contributing meaningful supervision).

### 5f BEATs and CLAP smoke (b25, parallel on cuda:2/cuda:3, 100 × 3 epoch)

| Encoder | runtime | loss start | loss end | steps/s |
|---|---:|---:|---:|---:|
| PANNs (5e ref) | 81 s | 1.09 | 0.5–0.9 | 1.55 |
| BEATs | 128 s | 1.0–1.3 | 0.55–0.72 | 0.59 |
| CLAP | 156 s | **9.26** | 0.7–0.9 | 0.48 |

**OBSERVATION (important for Step 7 — full training)**: CLAP starts at
loss ≈ 9 with `grad_norm` peaking around 660. PANNs/BEATs start at ≈ 1
with grad_norm < 20. Cause: CLAP encoder outputs have much larger
magnitude (sanity-test std: PANNs 0.013, BEATs 0.417, **CLAP 0.811**), so
the spliced audio embeddings dominate the LLM input early on and produce
very confident wrong logits.

`max_grad_norm=1.0` (already in `base.yaml`) saved the run — without
clipping, those 600+ gradient norms would have NaN'd. CLAP did
eventually converge to the same range as the others by epoch 3.

**Mitigations to consider before / during Step 7 for the CLAP run**:
1. Add a `LayerNorm` (or `RMSNorm`) at the end of the connector so the
   audio embeddings entering the LLM are roughly unit-scale — cheap and
   the most surgical fix.
2. Lower `connector_learning_rate` (already a separate field in the YAML;
   we're not using it yet — Trainer takes a single LR).
3. Increase `warmup_ratio` so the high-LR phase doesn't coincide with
   the highest-magnitude gradients.

For now: pipeline *works* for all three. Move to Step 6, revisit
mitigations only if CLAP's full-run loss doesn't behave.

## Step 6 — Eval ⏳ In progress

### Subtasks
- [x] 6a. `src/eval/load_model.py` — rebuild AudioLM from `final_adapter/` ✅
- [x] 6b. `src/eval/decode.py` — batched generate + parse over a record list ✅
- [x] 6c. `src/eval/metrics.py` — multi-label P/R/F1 over annotated pairs only ✅
- [x] 6d. `src/eval/openmic_eval.py` — orchestrator (load → generate → metric → save JSON) ✅
- [x] 6e. `scripts/evaluate.py` — entry point ✅
- [x] 6f. End-to-end sanity using `outputs/m1_panns_mini/final_adapter` on 200 test samples ✅

### Step 6 running notes

- **6f sanity result** (PANNs mini adapter, 200 test samples on b25:1):
    - n predictions = 200, n eval pairs = 449 (200 × ~2.2 annotated/sample)
    - micro F1 0.2476 (P=0.867, R=0.144), macro F1 0.0464
    - **All 200 samples predicted just `'guitar'`** — fully collapsed to the
      most frequent train label. This is *expected* behaviour for a model
      that was trained on only 100 random samples for 5 epochs; the
      important thing is that the entire eval *plumbing* is correct:
        - `model.generate(inputs_embeds=...)` returns only newly-generated
          tokens — `tokenizer.batch_decode` gives just `"guitar"`.
        - `parse_response` converts that to `['guitar']`.
        - per-class P/R/F1 maths line up: guitar precision 0.867 = 26 TP
          out of 30 total predictions on annotated pairs (guitar shows
          up positively in 26 of the 200 samples' annotations; we got
          all of those right because we always say guitar; we said guitar
          on 4 samples where it was annotated negative, hence 4 FP).
    - No errors at any layer (load adapter → generate → parse → metric →
      JSON save). `outputs/m1_panns_mini/final_adapter/eval/{predictions,metrics}.json`
      written.
- **Eval throughput** (PANNs, batch 8, max_new_tokens=64): ≈ 9 samples/s on
  cuda:1. So 5085 test samples ≈ 9-10 minutes per encoder for the full eval.
  CLAP/BEATs will be slower per step (longer audio sequences) — likely
  20-30 min each. Plan for ~1 GPU-hour of eval time across the three runs.
- **Implementation note**: the load function rebuilds AudioLM with
  `lora_cfg=None`, then calls `PeftModel.from_pretrained(model.llm, lora_dir)`
  to attach the *trained* LoRA. This works because `AudioLM.__init__` already
  resizes the base embeddings to add `<|audio|>` *before* PEFT wrapping,
  so the saved adapter's expected base shape matches.

## Pre-Step-7 hardening

Two fixes before launching M1 full training:

### (i) state_dict override on AudioLM (fixes pitfall #10)
HF Trainer's intermediate `_save_checkpoint` calls `model.state_dict()` and
serializes it via `safetensors`, which (a) failed on PANNs' non-contiguous
STFT weight, (b) would write 14+ GB of frozen base LLM weights anyway.
Override `state_dict()` to keep only `connector.*` and `*lora_*` keys.
Disk savings: ~14 GB → ~200 MB per checkpoint.

### (ii) connector output normalization — TRIED, REVERTED
Added `output_norm: {none, layernorm, rmsnorm}` knob to `MLPConnector`,
defaulted to `layernorm` in `base.yaml`. **Tried it on CLAP mini — made
things worse:**

| metric | no LayerNorm | LayerNorm (run A) | LayerNorm (run B) |
|---|---:|---:|---:|
| step 1 loss | 9.26 | 4.58 | (similar) |
| step 1 grad_norm | 658 | 138 | (similar) |
| end loss | 0.7–0.9 | **3.0** | 0.6 |
| end grad_norm | 5–30 | **2112** | 5–30 |
| `train_loss` (epoch avg) | 2.465 | **5.318** | 1.063 |

Two same-config runs differed by 5× in average train loss — this is
catastrophic non-determinism. Diagnosis (best guess): LayerNorm
normalises audio embeddings to unit scale, which is **20-100× larger
than typical Qwen text-token embedding scale**, so the LLM gets
unusually large activations on audio positions; combined with high
LR and no warmup, the LoRA adapter takes erratic update steps.

**Reverted** `output_norm` default back to `none` in `base.yaml`. The
knob remains in the connector code in case we want to revisit
(e.g. with explicit scale matching to text embeddings, or only on
CLAP). For now: rely on `max_grad_norm=1` clipping, which already
saved no-LayerNorm CLAP and let it converge.

If full-training CLAP still misbehaves, the smaller follow-up fix is
**LR warmup increase** (e.g. `warmup_ratio: 0.10` instead of `0.03`),
not LayerNorm. Recorded in PROGRESS for Step 7.

Final pre-Step-7 state:
* `state_dict()` override on AudioLM: KEPT (verified saves work, ckpt 232 MB).
* connector `output_norm`: code present, default `none`.

## Step 7 — M1 full training ⏳ Running on b25 (started 2026-04-30 ~01:38 UTC+8)

Three parallel `nohup` runs, fully detached from any ssh session:

```
PID 987631  cuda:1  m1_panns   1839 steps total   ~1.4 s/step  ETA ~40 min
PID 989403  cuda:2  m1_beats   1839 steps total   ~5.3 s/step  ETA ~2h40m
PID 991173  cuda:3  m1_clap    1839 steps total   ~7.2 s/step  ETA ~3h40m
```

(steps total = 9797 train / per_device_batch 4 / grad_accum 4 × 3 epochs ≈ 1839)

Log files (server-side, NFS — visible from any node):
- `/datapool/data3/storage/ruihan/debug/621_project/outputs/m1_panns/run.log`
- `/datapool/data3/storage/ruihan/debug/621_project/outputs/m1_beats/run.log`
- `/datapool/data3/storage/ruihan/debug/621_project/outputs/m1_clap/run.log`

To check progress later (any node, any session):
```bash
ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null 192.168.2.49 \
  "for e in m1_panns m1_beats m1_clap; do
     echo === \$e ===
     tail -1 /datapool/data3/storage/ruihan/debug/621_project/outputs/\$e/run.log | tr '\\r' '\\n' | tail -3
   done"
```

To verify processes still alive:
```bash
ssh ... "ps -p 987631,989403,991173 -o pid,etime,stat,cmd --no-headers"
```

### Pitfall #11 hit by all three runs at the very end of training
HF Trainer 5.x with `load_best_model_at_end=True` calls
`_issue_warnings_after_load(...)`, which reads
`self.model._keys_to_ignore_on_save`. `PreTrainedModel` defines this attr;
our plain `nn.Module` does not → `AttributeError`. The crash happens
**after** the final ckpt is written to disk, so `outputs/<exp>/checkpoint-1839/`
is intact, but `train.py`'s tail (manual `final_adapter/` save with
`model.llm.save_pretrained(...)` + `connector.pt`) does NOT run.

**Fixed in code**: added `_keys_to_ignore_on_save = None` class attribute
to `AudioLM`. **Caveat**: BEATs and CLAP were already running when this
fix landed; Python doesn't hot-reload modules, so they will hit the
same crash at training end. Workaround for them: see `scripts/finalize_adapter.py`
below.

### `scripts/finalize_adapter.py` — convert Trainer ckpt → final_adapter layout
Reads `checkpoint-N/model.safetensors` (which our `state_dict` override
trimmed to `connector.* + llm.*lora_*`), instantiates a fresh AudioLM
with LoRA, loads the trimmed state_dict into it (`strict=False`, base
LLM gets warned-but-fine missing), then writes:
```
final_adapter/
  lora/                       # PeftModel.save_pretrained — 2.3 GB!
  connector.pt
  tokenizer/
```
The 2.3 GB blob is because PEFT detects the embedding was resized
(`<|audio|>` token added) and auto-saves the full embedding + lm_head
on top of the LoRA matrices. Functionally correct — `eval/load_model.py`
reads it via `PeftModel.from_pretrained`. Disk-wasteful, but acceptable
for now.

After all three finish, run eval (Step 8 in spirit, but planned within Step 7):
```bash
for e in m1_panns m1_beats m1_clap; do
  CUDA_VISIBLE_DEVICES=N python scripts/evaluate.py \
    --config configs/exp/$e.yaml \
    --adapter outputs/$e/final_adapter \
    --batch 8
done
```

Then collate the three `metrics.json` into a single comparison table.

### M1 results (running tally)

#### PANNs ✅ — full train + eval done
- Train: 44m44s, loss 3.27 → 0.33, grad_norm peaked at 189 step 1, then ≤2
- Eval: 8m54s on 5085 test samples (10522 annotated eval pairs)

```
overall   micro F1 = 0.7214  (P=0.814, R=0.647)
          macro F1 = 0.6715
```
Top per-class F1: piano 0.942, guitar 0.941, synthesizer 0.909, cymbals 0.839,
violin 0.832, voice 0.806.
Bottom: clarinet 0.233, drums 0.443, bass 0.468, ukulele 0.470.
Model is precision-favoured (predicts conservatively); high P, lower R.
Files: `outputs/m1_panns/final_adapter/eval/{predictions,metrics}.json`

#### BEATs ✅ — full train + eval done
- Train: 2h48m27s, train_loss avg 0.295, end loss 0.15-0.18 (ep 2.97)
- Eval: 20m38s on 5085 test (batch 4)

```
overall   micro F1 = 0.7682  (P=0.797, R=0.742)
          macro F1 = 0.7352
```
BEATs > PANNs by ≈ 5 pts on micro F1 and ≈ 6 pts on macro F1.
Recall improved markedly (0.647 → 0.742); precision similar.
Files: `outputs/m1_beats/final_adapter/eval/{predictions,metrics}.json`

#### CLAP ✅ — full train + eval done
- Train: 3h41m46s, end loss 0.24-0.29 (ep 2.97), grad_norm 1.0-1.6
  (CLAP did NOT explode — `max_grad_norm=1` + `warmup_ratio=0.03` was sufficient,
  no LayerNorm needed)
- Eval: 20m on 5085 test (batch 4)

```
overall   micro F1 = 0.7505  (P=0.812, R=0.698)
          macro F1 = 0.7104
```
Files: `outputs/m1_clap/final_adapter/eval/{predictions,metrics}.json`

### M1 final comparison (RQ1: encoder choice)

| Encoder | params (M) | T at 10 s | micro F1 | micro P | micro R | macro F1 |
|---------|-----------:|----------:|---------:|--------:|--------:|---------:|
| **BEATs**  (self-supervised, iter3+ AS2M) | 90.3 | 496  | **0.7682** | 0.797 | **0.742** | **0.7352** |
| CLAP   (language-supervised, HTSAT-tiny + 630k-audioset) | 31.3 | 1024 | 0.7505 | 0.812 | 0.698 | 0.7104 |
| PANNs  (supervised, Cnn14 AudioSet) | 81.8 | 31   | 0.7214 | 0.814 | 0.647 | 0.6715 |

Ranking: **BEATs > CLAP > PANNs** on every aggregate metric.

Key observations:
1. **Precision is similar across all three (~0.80)**; the differentiator
   is **recall**. PANNs systematically misses positives that BEATs/CLAP
   catch — the precision-favoured "say less" tendency hits PANNs hardest.
2. **Class-wise wins**: BEATs leads 13/20 classes, CLAP leads 4 (guitar,
   drums, cello, organ — all distinctive-timbre / high-semantic classes
   that benefit from language-aligned pretraining), PANNs leads 3 (piano,
   trombone, banjo).
3. **PANNs has catastrophic failures on a few classes**:
   - clarinet 0.23 (vs BEATs 0.45 / CLAP 0.42)
   - drums 0.44 (vs BEATs 0.74 / CLAP 0.76)
   - bass 0.47 (vs BEATs 0.65 / CLAP 0.63)
   - ukulele 0.47 (vs BEATs 0.65 / CLAP 0.52)
   These are mostly timbre-ambiguous or transient-heavy instruments where
   AudioSet-trained CNN features are likely too coarse.
4. **BEATs and CLAP have very similar macro-F1 (0.74 vs 0.71)** despite
   CLAP having 1/3 the params and 33× the audio token count. The frame-level
   `fine_grained_embedding` from CLAP-HTSAT carries enough information for
   instrument identification, but BEATs' richer per-frame representation
   (496 tokens × 768 dim) wins overall.
5. **No CLAP collapse in full training** — the mini-overfit grad-norm 660
   spike (loss ≈ 9 at step 1) did not reproduce. Full data + LR warmup
   (3% warmup_ratio) + grad clip (1.0) = stable training.

## Step 8 (M2) — encoder unfrozen ⏳ Running on b25 (started 2026-04-30 ~06:50 UTC+8)

### Code changes before launch
1. `AudioLM.state_dict()` extended: when *any* encoder param is trainable,
   also keep `encoder.*` (with `.contiguous()` to defuse PANNs STFT
   non-contig safetensors bug). M1 ckpts unchanged in shape.
2. `scripts/finalize_adapter.py` writes `final_adapter/encoder.pt` when
   the trainer ckpt contained `encoder.*` keys.
3. `src/eval/load_model.py` loads `final_adapter/encoder.pt` over the
   pretrained encoder when present (M2). Absent → M1 behaviour unchanged.
4. New configs: `configs/exp/m2_{panns,beats,clap}_unfrozen.yaml`
   (only difference vs m1_*.yaml is `encoder.freeze: false`).

### Launch (3 parallel nohup)

```
PID 1142998  cuda:1  m2_panns_unfrozen   trainable=141.3M
PID 1145731  cuda:2  m2_beats_unfrozen   trainable=146.3M
PID 1147512  cuda:3  m2_clap_unfrozen    trainable=86.2M
```

Trainable param multiplier vs M1: PANNs ×2.3, BEATs ×2.6, CLAP ×1.5.
Logs at `outputs/m2_<enc>_unfrozen/run.log` (NFS).

ETA estimates (based on M1 throughput × 1.2 for extra encoder backward):
- PANNs: ≈ 55 min
- BEATs: ≈ 3h
- CLAP:  ≈ 4h

After all three finish: same `finalize_adapter.py` → `evaluate.py`
chain as Step 7. Per `eval/load_model.py` change, `final_adapter/encoder.pt`
will be picked up automatically and overlaid on the pretrained encoder
during eval.

### Pitfall #12 — BEATs has tied relative-attention-bias weights
At step 500 (first save_steps), BEATs M2 crashed inside `safetensors.save_file`:
> RuntimeError: Some tensors share memory ... [encoder.backbone.encoder.layers.0..11.self_attn.relative_attention_bias.weight]

BEATs ties one `relative_attention_bias` table across all 12 transformer
layers. `safetensors` refuses to write tensors that share storage.
The previous `.contiguous()` call in `state_dict()` does NOT detach
shared storage — it's still the same underlying buffer.

**Fix**: change the encoder branch to `v.detach().clone().contiguous()`,
materializing a private buffer per key. Wastes ~400 KB across the 12
duplicated relative-bias tables — negligible.

**Cost**: BEATs M2 lost 47 min of training (no salvageable ckpt because
save itself failed). Re-launched with the fix.

**CLAP M2 gamble**: was at step 1388/1839 (75%) when BEATs crashed; next
save is at step 1500 (~12 min away). HTSAT (Swin) typically uses per-block
relative position biases (not shared), so probably safe — chose to let
CLAP keep running rather than kill 2h47m of progress on a hypothesis.
**Outcome: gamble paid off** — CLAP M2 saved cleanly at step 1500, finished
training at step 1839 in 3h44m, and `train.py` even produced
`final_adapter/` directly (because the `_keys_to_ignore_on_save = None` fix
was already in place at the time CLAP M2 was launched, before BEATs hit
its issue). CLAP M2 did not need a separate `finalize_adapter.py` step.

### M2 final results (RQ2 part 1: frozen vs unfrozen encoder)

| Encoder | M1 micro / macro | M2 micro / macro | Δ micro | Δ macro |
|---------|---:|---:|---:|---:|
| PANNs | 0.7214 / 0.6715 | **0.7397 / 0.6991** | **+1.8** ↑ | **+2.8** ↑ |
| BEATs | **0.7682 / 0.7352** | 0.7078 / 0.6783 | **−6.0** ↓ | **−5.7** ↓ |
| CLAP  | **0.7505 / 0.7104** | 0.6735 / 0.6431 | **−7.7** ↓ | **−6.7** ↓ |

**Headline**: only PANNs benefits from unfreezing. BEATs and CLAP both
regress substantially. Pattern is concentrated in recall (precision drops
1–3 pts; recall drops ~10 pts on the regressing encoders).

**Interpretation**: PANNs' supervised AudioSet pretraining is close enough
to instrument tagging that further fine-tuning is a small, well-aligned
correction. BEATs' and CLAP's broader pretraining objectives
(self-supervised, contrastive language-alignment) cannot survive end-to-end
LM-cross-entropy gradients with a uniform 1e-4 LR — representational
breadth is destroyed faster than the connector + LoRA can adapt.

See `EXPERIMENTS.md` for the full discussion and per-class breakdowns.

## Step 9 — Follow-up runs (lower-LR + second seed) ⏳ Running on b25 (started 2026-04-30 ~22:35)

User decision after seeing M1/M2 single-seed results:
1. Run a "M2-LR" variant for **all three** encoders (encoder-only LR scaled
   to 1e-5 while connector + LoRA stay at 1e-4) to test the hypothesis that
   the BEATs/CLAP M2 regression is caused by uniform 1e-4 LR being too
   aggressive for broadly-pretrained encoders.
2. Cheaply estimate noise floor by running each of the 6 cells in the
   M1/M2 grid with a second seed (seed=43 in addition to seed=42).
3. Once we have N=2, decide whether the noise level warrants escalating
   to N=3 on key cells.

### Code changes
1. `src/training/trainer.py` — added `_maybe_build_optimizer(cfg, model)`
   that, when `cfg.training.encoder_lr_scale != 1.0` and the encoder has
   trainable params, builds a 2-group AdamW (encoder gets `base_lr * scale`,
   everything else `base_lr`). Otherwise falls back to HF Trainer's default.
2. `configs/base.yaml` — added `training.encoder_lr_scale: 1.0`.
3. `configs/exp/m2lr_{panns,beats,clap}_unfrozen.yaml` — same as M2 but
   `training.encoder_lr_scale: 0.1`.
4. `scripts/train.py` — added `--seed N` flag; non-default seed
   automatically appends `_seed{N}` to output dir.
5. `scripts/train.py` — extended end-of-train save to also write
   `final_adapter/encoder.pt` when the encoder is trainable (M2/M2-LR).

### Pitfall #13 — `$VAR` in `bash -c` after `nohup` does NOT see ssh shell vars
First chain launch failed because I set `PYTHON=...` in the outer ssh
shell and tried to use `$PYTHON` inside `nohup bash -c '...'`. The inner
bash is a fresh process and doesn't inherit shell vars (only env vars).
Result: `$PYTHON` was empty → bash tried to exec `scripts/train.py`
itself → `Permission denied`.
**Fix**: define the var *inside* the `bash -c` body
(`P=/path/python; CUDA_VISIBLE_DEVICES=N $P scripts/...`).

### Launch — 4 parallel chains, 9 train+eval pairs total

```
PID 1343711  card 0 (cuda:0)  ✗ failed (pitfall #13) — relaunched
PID 1343775  card 1 (cuda:1)  ✗ failed — relaunched
PID 1343848  card 2 (cuda:2)  ✗ failed — relaunched
PID 1343918  card 3 (cuda:3)  ✗ failed — relaunched
```

Re-launched chains (active):

| chain | cuda | runs | total ETA |
|---|---:|---|---:|
| card0 | 0 | m2lr_clap_unfrozen → m2lr_beats_unfrozen | ≈ 6h38m |
| card1 | 1 | m1_clap seed=43 → m1_beats seed=43       | ≈ 6h30m |
| card2 | 2 | m2_clap_unfrozen seed=43 → m2_beats_unfrozen seed=43 | ≈ 6h38m |
| card3 | 3 | m2lr_panns_unfrozen → m1_panns seed=43 → m2_panns_unfrozen seed=43 | ≈ 2h30m |

Verified after 45s: GPUs 0/1/2/3 at 87–100 % util, mem 24/44/45/61 GB,
trainable param sums match expected (PANNs M2-LR 141.3M, CLAP M2-LR 86.2M,
M1 CLAP s43 56.0M frozen, M2 CLAP s43 86.2M unfrozen). All four chains
running cleanly.

Logs at `outputs/chain_card{0,1,2,3}.log` (chain-level orchestration logs)
plus per-experiment `outputs/<exp>/run.log` and `outputs/<exp>/eval.log`.

### Trainable parameter sanity (all three confirmed)
```
encoder         0      (frozen)
connector  15-20 M     (full-precision, fully trainable)
lora       40.4 M      (28 layers × 7 modules × 2 = 392 params with grads)
llm_base        0      (LoRA freezes the base; nothing else trains)
embedding       0      (resize_token_embeddings rows are frozen by PEFT;
                        unused at runtime because <|audio|> is replaced
                        by connector outputs before the LLM sees it)
```

### Step 9 — completed 2026-05-01 ~06:31

All 9 follow-up runs (3 × M2-LR + 6 × seed=43) finished cleanly across
the four chains. No additional pitfalls beyond #13 hit during training
or eval; finalize_adapter was not needed (the `_keys_to_ignore_on_save`
fix held end-to-end).

Wall-clock per run (training only; eval is ~10 min PANNs, ~20 min BEATs/CLAP):

| chain | encoder × variant | train_runtime | end train_loss avg |
|---|---|---:|---:|
| card3 | PANNs M2-LR              | 45m | 0.488 |
| card3 | PANNs M1 seed=43         | 44m | 0.425 |
| card3 | PANNs M2 seed=43         | 44m | 0.523 |
| card1 | CLAP  M1 seed=43         | 3h41m | 0.369 |
| card1 | BEATs M1 seed=43         | 3h13m | 0.317 |
| card2 | CLAP  M2 seed=43         | 3h45m | 0.418 |
| card2 | BEATs M2 seed=43         | 3h15m | 0.348 |
| card0 | CLAP  M2-LR              | 3h46m | 0.392 |
| card0 | BEATs M2-LR              | 3h19m | 0.281 |

### Step 9 results (full grid)

```
                     micro_F1  micro_P  micro_R  macro_F1
PANNs  M1   seed=42   0.7214   0.815    0.647    0.6715
PANNs  M1   seed=43   0.7317   0.790    0.681    0.6966
PANNs  M2   seed=42   0.7397   0.797    0.690    0.6991
PANNs  M2   seed=43   0.7425   0.796    0.696    0.7021
PANNs  M2-LR seed=42  0.7578   0.804    0.716    0.7155   ← best PANNs (single-seed)
PANNs  M2-LR seed=43  0.7574   0.797    0.722    0.7228
BEATs  M1   seed=42   0.7682   0.797    0.742    0.7352
BEATs  M1   seed=43   0.7627   0.794    0.734    0.7299
BEATs  M2   seed=42   0.7078   0.783    0.646    0.6783
BEATs  M2   seed=43   0.7664   0.783    0.751    0.7369
BEATs  M2-LR seed=42  0.7699   0.787    0.753    0.7381   ← best BEATs / overall (single-seed)
BEATs  M2-LR seed=43  0.7671   0.791    0.744    0.7329
CLAP   M1   seed=42   0.7505   0.812    0.698    0.7104
CLAP   M1   seed=43   0.7541   0.820    0.698    0.7128
CLAP   M2   seed=42   0.6735   0.781    0.592    0.6431
CLAP   M2   seed=43   0.7412   0.776    0.710    0.7081
CLAP   M2-LR seed=42  0.7583   0.793    0.726    0.7254
CLAP   M2-LR seed=43  0.7660   0.785    0.747    0.7317   ← best CLAP (single-seed)

Two-seed mean (M2-LR): PANNs 0.7576/0.7192, BEATs 0.7685/0.7355, CLAP 0.7621/0.7286.
Best two-seed mean: BEATs M2-LR (0.7685 micro / 0.7355 macro).
```

### Headline observations from Step 9 (full discussion in EXPERIMENTS.md §6.3-§6.4)

1. **M2-LR (encoder LR=1e-5, rest=1e-4) is the best variant for ALL three
   encoders.** PANNs gains the most over M1 (+3.7 micro / +4.4 macro);
   BEATs M2-LR essentially ties M1 (+0.2 / +0.3); CLAP M2-LR slightly
   beats M1 (+0.8 / +1.5). For BEATs and CLAP this fully validates the
   §6.2 hypothesis that the M2 regression was driven by the encoder LR
   being too aggressive, not by representational damage being inevitable.

2. **M2 has high seed variance for BEATs/CLAP**; M1 does not; **M2-LR
   is even more stable than M1**.
   - M1 mean |Δmicro| across seeds = 0.65 pt (max 1.0)
   - M2 mean |Δmicro| across seeds = 4.3 pt (max 6.8)
   - **M2-LR mean |Δmicro| across seeds = 0.36 pt (max 0.8)** — *below*
     the M1 noise floor and an order of magnitude below M2's. The
     §6.4 prediction that M2-LR variance would be closer to M1 than to
     M2 is borne out, and is in fact conservative.
   - Seed=43 alone, BEATs M2 (0.7664) and CLAP M2 (0.7412) are within
     1 pt of M1 — i.e. with seed=43 the M2 "regression" disappears.
   - Two-seed averages: BEATs M2 = 0.7371 (M1 = 0.7654, Δ = −2.8 pt),
     CLAP M2 = 0.7074 (M1 = 0.7523, Δ = −4.5 pt). The regression is real
     on average but smaller than seed=42 alone suggested. PANNs M2 is
     stable across seeds (Δmicro = +0.3 pt seed42→seed43).
   - Two-seed M2-LR averages: PANNs 0.7576 (Δ vs M1 mean = +3.1 pt),
     BEATs 0.7685 (+0.3 pt), CLAP 0.7621 (+1.0 pt). All three encoders
     match or beat M1 in two-seed mean — the §6.3 single-seed picture
     holds with N=2.

3. **PANNs M2-LR drives huge per-class gains on hard classes**:
   - clarinet 0.233 → 0.352 (+0.120)
   - drums 0.443 → 0.802 (+0.359)
   - ukulele 0.470 → 0.610 (+0.140)
   - bass 0.468 → 0.551 (+0.083)
   The PANNs M1 catastrophic-class story from §6.1 is mostly fixable by
   a properly-paced unfreeze. BEATs and CLAP gain little per-class from
   M2-LR (most class deltas within ±0.03 of zero) — they were already
   near saturation at M1.

4. **No new pipeline pitfalls in Step 9.** The fixes from Steps 5-8 all
   held: state_dict override (#10) on AudioLM, BEATs shared relative-bias
   `.detach().clone()` (#12), `_keys_to_ignore_on_save = None` (#11),
   per-group optimizer for `encoder_lr_scale != 1.0` — all clean.

## Open work for the writeup

- ✅ Section 6.3 / 6.4 added to EXPERIMENTS.md (M2-LR + seed sensitivity).
- ✅ M2-LR seed=43 follow-up runs (PANNs/BEATs/CLAP) completed
  2026-05-01; results folded into §6.3/§6.4 and the limitations bullet
  in §8 was updated. The M2-LR variance is now N=2-characterized
  (mean |Δmicro| 0.0036, max 0.008) — tighter than M1.
- Possible Step 10 (M3) if time permits: two-stage tuning. With M2-LR
  matching M1 for BEATs/CLAP and beating M1 for PANNs, the question
  M3 should answer is whether a separate alignment stage (frozen
  encoder, connector-only warmup) before the M2-LR downstream stage
  pushes any encoder above its current ceiling. Not started.
- Limitations in EXPERIMENTS.md §8 are now: "single LR" is no longer an
  open issue (M2-LR addressed it); "single seed" is N=2-addressed
  across all 9 M1 / M2 / M2-LR cells; remaining gaps are N≥3 for the
  high-variance M2 cells, and the un-swept `encoder_lr_scale`.

## Step 10 (2026-05-02): §6.5 Encoder-only baselines — all 6 cells complete

Baseline experiments (linear probe + encoder fine-tune, no LLM) reveal a **critical architectural issue**:

**All 6 results**:
```
Setting                Micro F1    vs Audio-LM    Δ
──────────────────────────────────────────────────────
probe_panns            0.8007      vs M1 0.7266   +0.0741 ⚠⚠⚠
probe_beats            0.8264      vs M1 0.7654   +0.0610 ⚠⚠⚠
probe_clap             0.8167      vs M1 0.7523   +0.0644 ⚠⚠⚠
───────────────────────────────────────────────────────
ft_panns               0.8059      vs M2-LR 0.7576 +0.0483 ⚠⚠
ft_beats               0.8158      vs M2-LR 0.7685 +0.0473 ⚠⚠
ft_clap                0.8155      vs M2-LR 0.7621 +0.0534 ⚠⚠
───────────────────────────────────────────────────────
Mean (probe)           0.8146      vs 0.7481       +0.0665
Mean (FT)              0.8124      vs 0.7627       +0.0497
```

**Key insight**: This is NOT encoder-dependent. All three encoders follow the same pattern:
- Simple linear classifier beats 7B LLM + MLP connector by 5–7 points
- 18–19 out of 20 classes improve with the probe
- The encoder ranking is identical (BEATs ≈ CLAP > PANNs) but shifted +8 points with probe

**Root cause**: Causal LM loss (next-token prediction) ≠ multi-label BCE target. The audio-LM
framework adds indirection (generation → parsing) that multiplies errors on ambiguous instruments
(e.g., drums M1-PANNs 0.443 → probe 0.917, +47 pts). The encoder itself is strong (0.80+ frozen);
the LLM pipeline throttles it.

**For the report**: This is a valuable negative result. It shows encoder choice (RQ1) is necessary
but not sufficient; architecture matters more. The 6–7 point gap to OpenMIC baselines (≈0.84) is
explained by audio-LM overhead, not encoder weakness. Future work should explore multi-label decoders
(token classification, multi-span extraction) instead of auto-regressive generation.

**Full analysis**: EXPERIMENTS.md §6.5 updated with per-class breakdown, root cause ranking, and
implications for Milestone 3. See also §6.5.1 for unified cross-encoder pattern conclusion.

## Step 11 (2026-05-02): CMI-Bench instrument eval added — data + scripts + first batch run kicked off

### Why
Proposal §4 explicitly says evaluation is on the **instrument-related subset of CMI-Bench**;
all prior eval (Steps 1–10) was on OpenMIC `split01_test` only. EXPERIMENTS.md §8 had this
documented as an open limitation ("OpenMIC test set only ... we have not yet run on CMI-Bench").
Step 11 closes that gap.

CMI-Bench instrument-related tasks:
- **NSynth-Instrument** — multi-class (10 gold classes), top-1 accuracy
- **MTG-Instrument**   — multi-label (40 gold classes), micro/macro F1

### Data brought into the project tree
```
data/cmi/
├── NSynth/
│   ├── CMI_Nsynth_instrument.jsonl       # 4096 test rows (multi-class, 10 cls)
│   └── nsynth-test/audio/*.wav           # 4096 wav, 504 MB
└── MTG/
    ├── CMI_MTG_instrument.jsonl          # 5115 test rows (multi-label, 40 cls)
    └── audio-low/{XX}/{trackid}.flac     # 5115 flac, 30s 16kHz mono, 5.2 GB
third_party/CMI-bench/                    # the upstream repo (jsonl + scripts source), 1.2 GB
```

### Where the audio came from (so future-self knows how to re-create it)
- **NSynth-test**: `wget http://download.magenta.tensorflow.org/datasets/nsynth/nsynth-test.jsonwav.tar.gz`
  → 350 MB tarball → 504 MB unpacked (the released `nsynth-test/audio/*.wav` matches the
  jsonl path verbatim, no rebase needed beyond `data/cmi/NSynth/` prefix).
- **MTG-Instrument-test**: HuggingFace `nicolaus625/CMI-bench` ships everything as a single
  monolithic `test_data.zip` of ~58 GB (553 × 100 MB split-zip parts) — no per-task subset
  is exposed there. The official MTG-Jamendo `download.py` only goes via 100 audio-low tar
  buckets totalling **156 GB** (verified: instrument-test rows hit all 100 bucket suffixes
  00–99 evenly, so "subset of buckets" doesn't shrink it).
  Solution: **fetch each track individually from Jamendo's public CDN**, then ffmpeg cut
  to 30 s and resample to 16 kHz mono FLAC.
  - Endpoint (no API key needed):
    `https://mp3l.jamendo.com/?trackid=<TID>&format=mp31&from=app-devsite` (96 kbps full track)
  - Script: `scripts/download_mtg_instrument_test.py` (see file for retry / resume /
    `.part` atomic-rename details). 4 workers, ~45 min for the full 5115 tracks first
    pass; resume mode is just `--workers N` — `output_path.exists()` is the skip check.
  - All 5115 verified after the fact: zero misses, zero <100 KB suspect files,
    40 unique gold tags (top: piano 1627, synthesizer 1421, drums 1255, bass 1155).

### New code
| file | purpose |
|---|---|
| `src/data/cmi_dataset.py`  | parse CMI jsonl → `CMIRecord`, rebase paths (`data/MTG/...` → `data/cmi/MTG/...`, `.low.mp3` → `.flac`); also exports `NSYNTH_INSTRUMENT_CLASSES` (10) and `MTG_INSTRUMENT_CLASSES` (40, copied from CMI's `instrument_set`). |
| `src/eval/cmi_metrics.py`  | `compute_nsynth_accuracy` (CMI's substring + mutual-exclusion rule), `compute_mtg_f1` (multi-label hard-match micro/macro), `predict_labels_substring` (length-sorted matching so `acousticbassguitar` doesn't double-count `bass`/`guitar`). |
| `src/eval/cmi_decode.py`   | per-task `generate_cmi_predictions`; reuses CMI's instruction verbatim and appends `Audio: <\|audio\|>` to splice in audio embeds (one tokenization, replicated across batch — same trick as `openmic_eval.decode`). |
| `src/eval/cmi_eval.py`     | orchestrator: `evaluate_cmi_task(...)` for one task, `evaluate_cmi_both(...)` shares one model load across NSynth+MTG (saves ~30 s per adapter). |
| `scripts/evaluate_cmi.py`  | CLI: `--task {nsynth, mtg, both}`. Output → `<adapter>/eval_cmi_<task>/{predictions,metrics}.json`. |
| `scripts/evaluate_cmi_all.sh` | batch wrapper for the 18-cell matrix (M1 / M2 / M2-LR × {beats, clap, panns} × seed42/43); idempotent (skips cells with existing `metrics.json`); supports `--filter`, `--device`, `--limit` (smoke), `--force`. |

### How to run (commands future-self will need)

```bash
cd /datapool/data3/storage/ruihan/debug/621_project

# === Smoke test (1 adapter, 8 rows each task) — start here after a fresh setup ===
/datapool/data2/home/ruihan/micromamba/envs/mumt621/bin/python \
    scripts/evaluate_cmi.py \
        --config configs/exp/m1_panns.yaml \
        --adapter outputs/m1_panns/final_adapter \
        --task both --limit 8 --batch 4 --device cuda:1

# === Single adapter, full eval (NSynth 4096 + MTG 5115; ~40-45 min) ===
/datapool/data2/home/ruihan/micromamba/envs/mumt621/bin/python \
    scripts/evaluate_cmi.py \
        --config configs/exp/m2lr_beats_unfrozen.yaml \
        --adapter outputs/m2lr_beats_unfrozen/final_adapter \
        --task both --batch 4 --device cuda:1

# === All 18 cells, single GPU (~11 h) ===
bash scripts/evaluate_cmi_all.sh --device cuda:1

# === All 18 cells, 4-GPU parallel (~3 h) — what was actually run on 2026-05-02 07:09:57 ===
bash scripts/evaluate_cmi_all.sh --device cuda:1 --filter m1_   &
bash scripts/evaluate_cmi_all.sh --device cuda:2 --filter m2_   &
bash scripts/evaluate_cmi_all.sh --device cuda:3 --filter m2lr_ &
wait
tail -50 logs/cmi_eval/_summary.log
```

### How to monitor running jobs (no need to keep the launching shell open)

```bash
# Real-time tail of summary (file appears only after the FIRST cell completes both tasks)
until [ -f logs/cmi_eval/_summary.log ]; do sleep 30; done
tail -f logs/cmi_eval/_summary.log

# What is each parallel wrapper currently working on (tqdm uses \r — must `tr` first)
for log in logs/cmi_eval/m*.log; do
  echo "=== $log ==="
  tr '\r' '\n' < "$log" | grep -E "generate|Loading" | tail -1
done

# Are jobs still alive? (mtime within last 60 s = active)
for log in logs/cmi_eval/m*.log; do
  age=$(( $(date +%s) - $(stat -c %Y "$log") ))
  printf "  age=%4ds  size=%6dB  %s\n" "$age" "$(stat -c %s "$log")" "$log"
done
```

### Output paths
- `outputs/<cell>/final_adapter/eval_cmi_nsynth/{predictions, metrics}.json`
- `outputs/<cell>/final_adapter/eval_cmi_mtg/{predictions, metrics}.json`
- `logs/cmi_eval/<cell>.log`        — full stdout/stderr (model load + tqdm + summary)
- `logs/cmi_eval/_summary.log`      — one line per finished cell, format
  `[OK] <cell>  nsynth_acc=0.xxxx  mtg_micro=0.xxxx  mtg_macro=0.xxxx`

### Env trap (this stalled progress for ~1 h, document so it doesn't repeat)
- **base anaconda** (`/datapool/data2/home/ruihan/anaconda3/bin/python3`) has **peft 0.11.1**
  installed since 2024-06-06 (untouched). It cannot load any of our `final_adapter/lora/adapter_config.json`
  files because they contain peft-≥0.13 fields (`alora_invocation_tokens`, `corda_config`,
  `eva_config`, `lora_ga_config`, `arrow_config`, etc.) → `TypeError: LoraConfig.__init__()
  got an unexpected keyword argument 'alora_invocation_tokens'`.
- **mumt621** env is what training and OpenMIC eval used (peft 0.19.1, torch 2.11.0+cu128,
  transformers 5.7.0). Two equivalent paths exist on this NFS — both have identical contents:
  - `/datapool/data2/home/ruihan/micromamba/envs/mumt621/`  (← what `scripts/evaluate_cmi_all.sh` hardcodes in its `PY=...` line)
  - `/datapool/data3/storage/ruihan/micromamba/envs/mumt621/` (← what the top of this PROGRESS.md mentions)
- **Lesson**: every script that calls Python in this project **must** invoke
  `<mumt621>/bin/python` explicitly (or be run inside an activated mumt621 shell).
  Don't rely on the active conda env — base inherits in many shells and silently breaks loading.
  The CMI wrapper enforces this with a hardcoded `PY="${PY:-...mumt621/bin/python}"`,
  so it works regardless of the launching shell's active env.

### Protocol decisions worth flagging in the writeup
1. **Audio length truncation**. Training used `cfg.data.max_audio_seconds=10`. NSynth clips
   are 4 s (zero-padded to 10 s). MTG clips on disk are 30 s (we keep only the **first 10 s**
   to match training distribution). Proposal does not require 30 s eval; this is the safe
   default. If we want to evaluate on full 30 s later, would need a separate eval-only
   `max_audio_seconds=30` config + a model that's been exposed to long audio at training time
   (current encoders all support it but training samples were 10 s).
2. **NSynth label-space mismatch is real**. CMI-Bench's NSynth `instruction` field lists
   `{piano, guitar, violin, cello, trumpet, saxophone, flute, clarinet, drum, bass}` as
   the candidate set, but the actual gold labels are `{bass, brass, flute, guitar, keyboard,
   mallet, organ, reed, string, vocal}` — overlap = **{bass, flute, guitar} only**. Even a
   perfectly-instruction-following model is capped at ~30 % accuracy without seeing keyword
   `keyboard/organ/reed/...` it was never told to consider. We follow CMI's protocol (gold
   space defines accuracy), so all our NSynth numbers will be correspondingly low. Not our
   bug — it's CMI's data design.
3. **MTG metric**: CMI paper reports BERT/GTE-Qwen embedding ROC-AUC + PR-AUC for MTG (soft
   semantic match). Our proposal commits to **hard-match micro/macro F1 (Sokolova & Lapalme
   2009)**. So our MTG numbers are *not* directly comparable to the CMI leaderboard, but they
   are directly comparable to our existing OpenMIC F1 cells. We chose hard-match for
   interpretability and to avoid pulling in the BGE/GTE/BERT embedding stack.

### Currently running (snapshot at the time this section was written)
- **Started**: 2026-05-02 07:09:57 CST on host `b8`
- **Layout**: 3 parallel wrappers, one per filter, separated by GPU
  - `cuda:1` → `--filter m1_`     → 6 cells (m1_{beats,clap,panns} × seed42/43)
  - `cuda:2` → `--filter m2_`     → 6 cells (m2_{beats,clap,panns}_unfrozen × seed42/43)
  - `cuda:3` → `--filter m2lr_`   → 6 cells (m2lr_{beats,clap,panns}_unfrozen × seed42/43)
- **First cell ETA**: ~07:55 (file `logs/cmi_eval/_summary.log` appears at this point)
- **Full batch ETA**: ~11:40 (3 cells × 6 cells/wrapper × ~45 min)
- **Sanity check**: launching shell was in `(base)` env, but `scripts/evaluate_cmi_all.sh:26`
  hardcodes `PY=.../mumt621/bin/python`, so each subprocess runs in mumt621 — verified by
  grepping the live log files and seeing
  `/datapool/data2/home/ruihan/micromamba/envs/mumt621/lib/python3.10/...` in the import
  warnings. **No re-run needed despite the wrong active env at launch.**
- **Ctrl+C precaution**: user pressed Ctrl+C on the foreground `wait` — that interrupts
  `wait` only, the 3 background `bash` wrappers stay alive in their own pgids. Verified
  via NFS log mtimes (still ticking 1 s ago at the time of writing).

### Batch finished 2026-05-02 ≈ 13:39 — total 18 / 18 cells done in ≈ 4 h 12 min
- Original 4-GPU layout (started 07:09:57, used cuda:1/2/3 only, 3 GPUs idle on b8) was killed
  ≈ 09:25 after 3 cells finished, then re-launched as 8-GPU `evaluate_cmi_redistribute.sh` at
  09:27:47 to use all 8 b8 GPUs (cuda:0..7). Round-robin lane assignment, sequential within
  a lane, 2 cells per lane (cuda:7 had only 1). Stagger between lane spawns added later in
  case of NFS contention but turned out unnecessary for this run (the first 8-GPU launch hit
  ≈ 8 min of slow simultaneous model load over NFS, then settled at ≈ 5 s/batch on MTG).
- All 18 cells `metrics.json` written with full sample counts (NSynth 4096 / MTG 5115).
- One-line summary lives at `logs/cmi_eval/_summary.log`.
- Headline numbers: see EXPERIMENTS.md §6.6.1 (full grid + tables) and §7 finding 7
  (cross-dataset takeaway in one paragraph).

### Snapshot of the 18-cell grid (mean across seeds 42, 43)

| | NSynth acc | MTG micro F1 | MTG macro F1 |
|---|---|---|---|
| **M1**     beats / clap / panns  | 0.140 / 0.180 / 0.157 | 0.210 / 0.231 / 0.231 | 0.063 / 0.064 / 0.067 |
| **M2**     beats / clap / panns  | 0.142 / 0.171 / **0.065** | **0.090** / **0.149** / 0.220 | 0.031 / 0.043 / 0.062 |
| **M2-LR**  beats / clap / panns  | 0.122 / 0.177 / 0.154 | 0.204 / 0.216 / 0.207 | 0.065 / 0.060 / 0.061 |

Bold = catastrophic outliers (BEATs M2 / CLAP M2 collapse on MTG, mirroring §6.2 OpenMIC
finding; PANNs M2 collapse on NSynth, novel here).

### What §6.6 / §7 / §8 captured (so the conversation can be lost)
- **EXPERIMENTS.md §6.6** (new): full setup, protocol notes (audio length, NSynth label-space
  mismatch, hard-match-vs-BERT-AUC), the three result tables above, 5 cross-dataset findings.
- **EXPERIMENTS.md §7 finding 7** (new bullet): one-paragraph headline of the cross-dataset
  takeaway.
- **EXPERIMENTS.md §8** (updated): "OpenMIC test set only" struck, replaced with two
  residual caveats (hard-match downward bias on MTG, NSynth ~30 % accuracy ceiling).

### Quick prompt to Claude if this conversation is lost
> "We added CMI-Bench instrument eval to the project (Step 11 in PROGRESS.md). The full
> 18-cell × 2-task batch finished 2026-05-02 ≈ 13:39. See EXPERIMENTS.md §6.6 for the
> writeup. `logs/cmi_eval/_summary.log` has the one-line summary; per-cell metrics are at
> `outputs/<cell>/final_adapter/eval_cmi_{nsynth,mtg}/metrics.json`. Use mumt621 env
> (`/datapool/data2/home/ruihan/micromamba/envs/mumt621/bin/python`) for any further
> eval — base env's peft 0.11.1 will break adapter loading."

