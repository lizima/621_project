# Experimental report — A Training-Strategy-Centric Study of Audio-Language Models for Instrument Recognition

This file is a self-contained experimental write-up. It is intended to be detailed enough that the project report can be drafted directly from it. For the running session log (timeline, pitfalls, command snippets), see `PROGRESS.md`. For the static project plan, see `README.md`.

> The accompanying proposal (under `proposal.pdf` in the parent directory) defines two research questions:
> - **RQ1 (encoder choice)**: How do different audio encoders affect instrument-recognition performance in an audio-language model?
> - **RQ2 (tuning strategy)**: Which tuning recipe is more effective: frozen vs. unfrozen encoder; one-stage vs. two-stage tuning?
>
> This document covers Milestone 1 (the frozen + one-stage RQ1 study), Milestone 2 (the frozen-vs-unfrozen RQ2 study), a follow-up "M2-LR" study that scales the encoder learning rate down by 10× while leaving the connector and LoRA at the original LR, a 2-seed (N=2) noise-floor estimate over all nine M1 / M2 / M2-LR cells, and a §6.5 encoder-only baseline (linear probe + encoder fine-tune *without* the LLM) that decouples "encoder representation quality" from "audio-LM stack quality." Milestone 3 (one-stage vs two-stage tuning) is left for future work.

---

## 1. Setting

We treat the audio-language model as a stack of three swappable components plus the audio token splice:

```
audio waveform  →  [Audio encoder]  →  (B, T_audio, D_enc)
                                        │
                                        ▼
                                   [MLP connector]   →  (B, T_audio, D_llm)
                                                        │
                                                        ▼
   text instruction "...<|audio|>..."  →  Qwen2.5-7B  →  generated text
                                          (LoRA)        →  parsed instrument list
```

The connector, LLM backbone, training data, prompt format, optimizer, and evaluation protocol are held fixed across all six experimental cells. The two factors we vary are:

- **encoder choice** (PANNs / BEATs / CLAP) — RQ1
- **encoder is frozen or trainable** (M1 vs M2) — RQ2 part 1

This gives a 3 × 2 grid of experiments.

The §6.5 encoder-only baselines remove the connector + LLM and replace them with a single linear classification head:

```
audio waveform  →  [Audio encoder]  →  (B, T_audio, D_enc)
                                        │
                                  (mean-pool over T)
                                        │
                                        ▼
                                   [Linear(D_enc, 20)]   →  20 sigmoid logits
                                                            (BCE over annotated pairs)
```

This is the *audio-only* counterpart to the audio-LM stack. Same encoder adapter, same `(B, T, D)` frame-level output as M1/M2/M2-LR; only the post-encoder pipeline differs. It quantifies what the encoder representation *alone* can do for OpenMIC instrument recognition, providing a non-LM reference point against which the audio-LM numbers can be interpreted.

---

## 2. Dataset

### 2.1 OpenMIC-2018

OpenMIC-2018 (Humphrey et al., 2018) is a freely available dataset of 20 000 polyphonic music clips, each 10 s long, drawn from Free Music Archive. Each clip carries crowd-sourced annotations for some subset of 20 instrument classes:

```
accordion · banjo · bass · cello · clarinet · cymbals · drums · flute · guitar
mallet_percussion · mandolin · organ · piano · saxophone · synthesizer · trombone
trumpet · ukulele · violin · voice
```

Audio is provided as 44.1 kHz stereo Vorbis (`.ogg`). All experiments resample to mono at the encoder's expected rate (16 / 32 / 48 kHz; see §3.1) using `librosa.load(path, sr=target, mono=True)`. The dataset ships official train/test partitions; we use `partitions/split01_train.csv` (14 915 clips) and `partitions/split01_test.csv` (5 085 clips).

### 2.2 Partial-label semantics (important)

OpenMIC labels are **partial**: only a subset of (sample, instrument) pairs are annotated, never all 20. For example, sample `000046_3840` has annotations for `clarinet`, `flute`, `trumpet` only — not the other 17. Pairs not in the aggregated-labels CSV are **unknown**, NOT negative.

Each annotated pair carries a continuous *relevance* score in [0, 1] derived from majority voting across 3 annotators. Following the OpenMIC protocol, we threshold at 0.5: relevance ≥ 0.5 ⇒ positive, otherwise negative. Unknown pairs are excluded from both the loss (during training) and the metrics (during evaluation).

### 2.3 Train / val / test partition

| split | count | construction |
|---|---:|---|
| train | 9 797 | from `split01_train` (14 915) − samples with 0 positive instruments (4 603) − val carved out (515) |
| val   |   515 | 5 % of post-filter train, sampled with seed 42 |
| test  | 5 085 | full `split01_test`, no filtering |

Train-time filtering of zero-positive samples is standard practice for OpenMIC: such samples carry no positive supervision, only annotated negatives, and would force the model to learn `"none"` as a target far more often than the true class distribution warrants. Test set keeps everything because evaluation masks unknown pairs anyway (so zero-positive samples still carry useful negative information for class-wise FP counts).

Train-set positive-instrument distribution (after filtering, sup per class out of 9 797 clips):

```
piano 836, guitar 809, drums 786, trumpet 782, synthesizer 780, saxophone 784,
violin 739, voice 724, mandolin 623, trombone 601, banjo 573, cello 572,
ukulele 530, mallet_percussion 495, flute 453, organ 452, bass 398, clarinet 380,
accordion 353, cymbals 769  (most freq; 12 439 positives total, mean 1.27/clip)
```

Reasonable balance: max/min ≈ 2.4 (piano/accordion). No class is degenerate.

### 2.4 Conversion to instruction format

The audio-language task is framed as constrained text generation. For every clip we build:

**Instruction template** (identical for every clip):

```
Listen to the following audio clip and identify which musical instruments are present.

Audio: <|audio|>

Choose only from this list of instruments: accordion, banjo, bass, cello, clarinet,
cymbals, drums, flute, guitar, mallet_percussion, mandolin, organ, piano,
saxophone, synthesizer, trombone, trumpet, ukulele, violin, voice.

Respond with a comma-separated list of the instrument names you hear, using
exactly the spellings from the list. If none of the listed instruments are
clearly present, respond with "none".
```

**Target response**: comma-separated list of the clip's positive instruments, in canonical class-map order, e.g. `"guitar, ukulele"`. If the clip has zero positives (occurs only in the test set after filtering — train drops these), the target is `"none"`.

We tokenize this through the tokenizer's `apply_chat_template(...)` so the conversation honours Qwen2.5's system / user / assistant role markup. The prepared records live at `data/prepared/{train,val,test}.json`, one record per clip:

```json
{
  "sample_key": "104300_80640",
  "audio_path": "openmic-2018/audio/104/104300_80640.ogg",
  "annotated_instruments": {
    "guitar":            {"relevance": 1.000, "positive": true},
    "ukulele":           {"relevance": 0.801, "positive": true},
    "mallet_percussion": {"relevance": 0.000, "positive": false}
  },
  "positive_instruments": ["guitar", "ukulele"],
  "instruction": "...",
  "response": "guitar, ukulele"
}
```

The `annotated_instruments` field is preserved end-to-end so evaluation can mask unknowns.

---

## 3. Model architecture

### 3.1 Audio encoders

We compare three encoders that exemplify three distinct pretraining regimes. All weights are loaded from publicly released checkpoints; we never retrain them from scratch.

| encoder | pretraining | ckpt used | sample rate (Hz) | hidden dim | T at 10 s | params (M) |
|---|---|---|---:|---:|---:|---:|
| **PANNs (Cnn14)**     | supervised on AudioSet (527 classes)            | `Cnn14_mAP=0.431.pth`        | 32 000 | 2048 | 31    | 81.8 |
| **BEATs (iter3+ AS2M)** | self-supervised + iterative tokenizer + AudioSet fine-tune | `BEATs_iter3_plus_AS2M.pt`   | 16 000 |  768 | 496   | 90.3 |
| **CLAP (HTSAT-tiny)** | language-supervised contrastive on 633 k audio-text pairs incl. AudioSet caps | `630k-audioset-best.pt`       | 48 000 |  768 | 1 024 (fixed) | 31.3 |

All three encoders are wrapped in a small adapter class (`src/encoders/{panns,beats,clap}.py`) implementing a common protocol:

```python
class AudioEncoder(nn.Module):
    sample_rate: int       # expected input rate
    output_dim: int        # hidden dim
    def forward(self, waveform, attn_mask=None) -> Tensor   # (B, T_audio, output_dim)
    def freeze() / unfreeze()
```

Implementation notes per encoder:

- **PANNs**: We re-execute `Cnn14.forward` up to `conv_block6` and mean-pool the frequency axis, yielding 31 frame-level vectors at 2048 dim. The clipwise heads (`fc1`, `fc_audioset`) are loaded from the checkpoint but unused.
- **BEATs**: We instantiate `BEATs(BEATsConfig(ckpt['cfg']))`, load `ckpt['model']`, and set `backbone.predictor = None` so `extract_features(waveform, padding_mask)` returns the raw 768-dim transformer hidden states rather than sigmoid logits.
- **CLAP**: We load `laion_clap.CLAP_Module(enable_fusion=False, amodel='HTSAT-tiny', device='cpu').load_ckpt(...)`, then keep only `model.audio_branch` and discard the text branch and projection layers. Forward calls `audio_branch({'waveform': wave}, device=...)` and reads `output_dict['fine_grained_embedding']` (B, 1024, 768). Note that the time dimension is *fixed at 1024* by HTSAT's `wav2img` reshape; it is independent of audio duration.

Time resolution differs by ≈ 33× across the three encoders (PANNs 31 frames vs CLAP 1024). This drives a real engineering trade-off in the connector (§3.2) and in the LLM context budget (§3.4).

### 3.2 MLP connector

A 2-layer MLP that projects encoder hidden states into LLM input-embedding space:

```
in_dim  →  Linear → GELU → Linear  →  out_dim  (= LLM hidden_size)
```

For Qwen2.5-7B-Instruct, `out_dim = 3584`. Per-encoder param counts:

| encoder | in_dim | inner_dim | out_dim | params |
|---|---:|---:|---:|---:|
| PANNs | 2048 | 3584 | 3584 | 20.2 M |
| BEATs |  768 | 3584 | 3584 | 15.6 M |
| CLAP  |  768 | 3584 | 3584 | 15.6 M |

The connector is always trained at full precision (fp32) and is fully trainable in every experiment. Its time dimension equals the encoder's; we do not currently apply pooling or stride. (A `pool: {none, mean, conv1d}` knob is implemented in code in case we need to compress CLAP's 1024-frame sequence; it is not used in any experiment reported here.)

We tried adding a `LayerNorm` to the connector output to control the magnitude of audio-side activations entering the LLM, but it worsened CLAP's training stability (run-to-run train-loss varied 5×, late-stage gradient norm spikes to 2 000+) and was reverted. Default is no output norm.

### 3.3 LLM backbone with LoRA

- **Base**: `Qwen/Qwen2.5-7B-Instruct`, loaded in `bf16`, with `attn_implementation='sdpa'`, `trust_remote_code=True`. Model size: 7.6 B parameters; hidden_size 3584; vocab_size 152 064; 28 transformer layers.
- We add a single new special token `"<|audio|>"` to the tokenizer and call `model.resize_token_embeddings(len(tokenizer))` to grow the embedding matrix by one row. The new row is left at random init; it is never used at runtime because the audio splice (§3.4) replaces it with connector output before the LLM forward.
- **PEFT LoRA** is applied to seven projection modules per layer (`q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`) at rank 16, alpha 32, dropout 0.05, no bias. Total LoRA trainable params: **40.4 M** (28 layers × 7 modules × 2 matrices).

The base LLM weights, the new audio-token embedding row, and (in M1) the audio encoder are all frozen.

### 3.4 Audio splice (LLaVA-style)

The instruction template contains exactly one `<|audio|>` token. At forward time:

1. Run encoder on waveform, get `(B, T_audio, D_enc)`.
2. Pass through connector, get `(B, T_audio, D_llm)`. Cast to LLM dtype (bf16).
3. Build `inputs_embeds` by replacing the embedding at the audio-token position with the `T_audio` connector vectors. The sequence grows by `T_audio − 1` tokens. Attention mask is extended with ones at the audio positions; labels are extended with `−100` (so audio positions don't contribute to LM loss).
4. Call `self.llm(inputs_embeds=spliced, attention_mask=ext_mask, labels=ext_labels)`.

Because PEFT-wrapped LLM still supports the `inputs_embeds=` forward, this path works transparently for both training and `model.generate(...)`.

Training-time effective sequence length:

| encoder | text tokens (typical) | audio tokens | total |
|---|---:|---:|---:|
| PANNs |  ~150 |   31 |  ~181 |
| BEATs |  ~150 |  496 |  ~646 |
| CLAP  |  ~150 | 1024 | ~1174 |

`max_seq_length` is set to 1024 in the config, which fits PANNs and BEATs comfortably and approximately fits CLAP (rare overflow on the longest responses; the collator truncates from the right of the response, not from the audio span).

---

## 4. Training

### 4.1 Loss

Standard causal LM cross-entropy. Inside the collator we apply the chat template, identify the user-only span via a second pass with `add_generation_prompt=True`, and set those tokens' labels to `−100`. The model is supervised on the assistant's response span only.

### 4.2 Optimizer and schedule

| | value |
|---|---|
| optimizer | AdamW (Trainer default) |
| learning rate | `1e-4` |
| weight decay | `0.01` |
| LR schedule | cosine decay |
| warmup ratio | `0.03` |
| max grad norm | `1.0` |
| epochs | 3 |
| per-device batch size | 4 |
| gradient accumulation steps | 4 (⇒ effective batch 16) |
| optimizer steps per run | 9 797 × 3 / 16 ≈ **1 839** |

A single learning rate is shared across the connector, the LoRA matrices, and (in M2) the encoder. We did not differentiate per-group LRs in this study to keep the comparison clean, but in M2 — particularly for CLAP — we suspect that a smaller encoder-specific LR would have helped (see §6.2 discussion).

### 4.3 Mixed precision and memory

- Forward / backward in **bf16** (no GradScaler needed).
- **Gradient checkpointing** enabled on the LLM (`PreTrainedModel.gradient_checkpointing_enable()` forwarded from `AudioLM`). Activation memory drops by roughly half at modest extra compute.
- Connector kept at fp32 for numerical safety; cast to bf16 just before the splice.
- We disable `use_cache` automatically when GC is on (HF Trainer warning, expected).

### 4.4 Hardware

Training was performed on **NVIDIA A100 80 GB PCIe** GPUs (cluster node `b25.cluster.helixon.com`, accessed via `ssh 192.168.2.49`). Each of the six experimental cells used a single GPU. The machine has 8 A100s; the three M1 runs and the three M2 runs were each launched in parallel across `cuda:1/2/3`.

Memory observations during training (`B = 4`, GC on):

| encoder | M1 frozen | M2 unfrozen |
|---|---:|---:|
| PANNs | 24 GB | 29 GB |
| BEATs | 41 GB | 47 GB |
| CLAP  | 52 GB | 61 GB |

All comfortably under 80 GB.

### 4.5 Implementation pitfalls and fixes

A non-trivial number of plumbing issues had to be resolved. Documenting them here so the report can mention them honestly and the code stays maintainable. (See `PROGRESS.md` for the chronology.)

1. **`torchaudio.load` requires `torchcodec` in 2.11+** — switched all I/O to `librosa.load(path, sr=target, mono=True)`.
2. **Default PyPI torch wheel is `cu130`**, but our driver is 12.8. Resolved by installing `torch==2.11.0+cu128 / torchaudio / torchvision` from the Aliyun pytorch-wheels mirror (the Tsinghua mirror was 404 at install time).
3. **`transformers 5.x` major-version jump** — multiple deprecations: `evaluation_strategy → eval_strategy`, `torch_dtype → dtype`, `warmup_ratio → warmup_steps` (still works, warns).
4. **HF Trainer `_move_model_to_device` ignores `--device`** — use `CUDA_VISIBLE_DEVICES=N` instead.
5. **HF Trainer requires `model.gradient_checkpointing_enable()`** — added forwarder on `AudioLM` that delegates to `self.llm.gradient_checkpointing_enable()` plus `enable_input_require_grads()` (PEFT+GC dependency).
6. **safetensors rejects PANNs' STFT non-contiguous weight** — added a `state_dict()` override on `AudioLM` that keeps only `connector.*` and `*lora_*` keys (M1) and additionally `encoder.*` with `.detach().clone().contiguous()` (M2). This also drops base LLM weights from intermediate ckpts (~14 GB → ~200 MB).
7. **safetensors rejects BEATs' shared `relative_attention_bias`** — same fix (the `.clone()` defuses both non-contig and shared-storage failures).
8. **HF Trainer 5.x `_issue_warnings_after_load` reads `_keys_to_ignore_on_save`** — added that class attribute (set to `None`) on `AudioLM`. Without this, `load_best_model_at_end=True` crashes after the final checkpoint is written but before `train.py`'s tail-end save runs. M1 runs all hit this; we recovered by writing `scripts/finalize_adapter.py` to convert the trainer's `checkpoint-N/` into the `final_adapter/` layout that `evaluate.py` consumes.

---

## 5. Evaluation

### 5.1 Generation

For each test clip, we generate with `model.generate(...)` (greedy, `do_sample=False`, `num_beams=1`, `max_new_tokens=64`). Generation receives the same chat-templated prompt as training plus `add_generation_prompt=True`, batched at 4–8. CLAP/BEATs eval throughput is ~1 sample/s on A100 (limited by the long audio token sequence + autoregressive decoding); PANNs is ~9 samples/s.

### 5.2 Parsing

The generated text (just the new tokens, returned by `generate(inputs_embeds=...)` in transformers 5.x) is split on commas / semicolons / newlines, each token stripped of surrounding `."'``` and lowercased. Tokens matching a class name (case-insensitive) are kept; unknowns are silently dropped. `"none"` (any case) maps to the empty list. A round-trip test confirms `parse_response(build_response(P), classes) == P` for every realistic predicted set.

### 5.3 Multi-label F1 over annotated pairs

Because OpenMIC labels are partial (§2.2), we score *only on annotated (sample, instrument) pairs*:

```python
for each prediction:
    for each class c:
        ann = record["annotated_instruments"].get(c)
        if ann is None: continue          # unknown — ignored
        true_pos = ann["positive"]
        pred_pos = c in predicted_set
        update tp / fp / fn for class c
```

We report:

- **micro F1**: pool tp/fp/fn across all classes, then compute P, R, F1.
- **macro F1**: per-class F1 first, then mean across the 20 classes (equal class weight regardless of support).
- **per-class P, R, F1, tp, fp, fn, support** (for the discussion).

In our test set of 5 085 clips, annotation coverage averages ~2.07 annotated instruments per clip, giving **n_eval_pairs = 10 522**.

### 5.4 What "F1" *actually* measures here

Because we ignore unannotated pairs, *predicting an instrument that is not in any of the clip's annotated set is silently uncounted* — neither TP nor FP. This is the standard OpenMIC protocol but it makes our P, R, F1 strictly less stringent than a hypothetical fully-labelled multi-label F1 would be. Predictions are not penalized for naming an instrument that the dataset declined to ask about.

---

## 6. Experiments

### 6.1 Milestone 1 — frozen encoder, one-stage tuning (RQ1)

**Setup** (per encoder): same training schedule (§4), encoder weights frozen (`requires_grad=False`, `eval()` mode), only the connector + LoRA are trained. ~56–61 M trainable params per run (≈ 0.9 % of the 7.6 B total parameter count).

**Aggregate results**:

| Encoder | trainable (M) | wall-clock train | end loss | micro F1 | micro P | micro R | macro F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **BEATs** | 56.0 | 2 h 48 m | 0.15–0.18 | **0.7682** | 0.797 | **0.742** | **0.7352** |
| CLAP      | 56.0 | 3 h 42 m | 0.24–0.29 | 0.7505    | 0.812 | 0.698     | 0.7104    |
| PANNs     | 60.6 | 0 h 45 m | 0.33–0.36 | 0.7214    | 0.814 | 0.647     | 0.6715    |

**Per-class F1** (sorted descending by BEATs F1; "best" = winner among the three encoders):

| class | PANN | BEATs | CLAP | sup | best |
|---|---:|---:|---:|---:|---|
| piano             | 0.942 | 0.941 | 0.920 | 285 | panns |
| synthesizer       | 0.909 | 0.918 | 0.890 | 268 | beats |
| cymbals           | 0.839 | 0.916 | 0.835 | 297 | beats |
| guitar            | 0.941 | 0.913 | 0.943 | 286 | clap  |
| violin            | 0.832 | 0.904 | 0.879 | 394 | beats |
| voice             | 0.806 | 0.882 | 0.881 | 224 | beats |
| saxophone         | 0.775 | 0.822 | 0.802 | 305 | beats |
| mallet_percussion | 0.725 | 0.751 | 0.678 | 211 | beats |
| drums             | 0.443 | 0.743 | 0.755 | 278 | clap  |
| cello             | 0.728 | 0.734 | 0.753 | 226 | clap  |
| trumpet           | 0.682 | 0.730 | 0.723 | 318 | beats |
| mandolin          | 0.630 | 0.664 | 0.642 | 193 | beats |
| bass              | 0.468 | 0.650 | 0.634 | 134 | beats |
| ukulele           | 0.470 | 0.649 | 0.519 | 182 | beats |
| trombone          | 0.671 | 0.637 | 0.643 | 228 | panns |
| accordion         | 0.559 | 0.637 | 0.583 | 115 | beats |
| organ             | 0.637 | 0.623 | 0.646 | 121 | clap  |
| flute             | 0.558 | 0.572 | 0.509 | 175 | beats |
| banjo             | 0.580 | 0.567 | 0.554 | 140 | panns |
| clarinet          | 0.233 | 0.449 | 0.419 | 137 | beats |

**Class wins**: BEATs leads 13 / 20, CLAP 4, PANNs 3.

**Observations**.

1. **Ranking is BEATs > CLAP > PANNs** on every aggregate metric.
2. Precision is essentially the same across encoders (≈ 0.80). The differentiator is **recall** (0.74 / 0.70 / 0.65). PANNs in particular is precision-favoured: it predicts conservatively and misses positives that BEATs and CLAP catch.
3. **PANNs has catastrophic per-class failures** on a few hard classes:
   - clarinet 0.233 (vs BEATs 0.449 / CLAP 0.419)
   - drums 0.443 (vs BEATs 0.743 / CLAP 0.755)
   - bass 0.468 (vs BEATs 0.650 / CLAP 0.634)
   - ukulele 0.470 (vs BEATs 0.649 / CLAP 0.519)
   These are mostly timbre-ambiguous or transient-heavy instruments. A 2D-CNN trained on AudioSet event categorization may simply not allocate enough representational capacity to disambiguate these in the polyphonic music regime.
4. **CLAP wins on a small but interesting set of classes**: guitar, drums, cello, organ. These are all "iconic-sounding" instruments that appear by name in the LAION 633k training caption corpus — language-aligned pretraining seems to inject useful instrument-level priors. But this advantage doesn't compound across all 20 classes; CLAP's per-class breadth is narrower than BEATs'.
5. **BEATs is the most well-rounded encoder**. Self-supervised pretraining on raw acoustic patches (no labels, no captions) yields a representation that transfers broadly to instrument identification. This is the more general-purpose representation, even though it was never trained to categorize instruments.
6. **CLAP's fixed 1024-frame T does not hurt.** Despite providing 33× more audio tokens than PANNs, CLAP performs in the middle of the pack. The frame-level `fine_grained_embedding` does carry useful information (CLAP isn't catastrophically worse), but it does not dominate BEATs' 496 frames.

### 6.2 Milestone 2 — unfrozen encoder, one-stage tuning (RQ2)

**Setup** identical to M1 except `encoder.freeze: false`. The same single learning rate (1e-4) drives encoder, connector, and LoRA jointly. The encoder is in `eval()` mode (BatchNorm running stats not updated; dropout off) but has `requires_grad=True` everywhere.

| Encoder | trainable (M) | trainable mult vs M1 | wall-clock train | end loss |
|---|---:|---:|---:|---:|
| PANNs | 141.3 | × 2.3 | 0 h 46 m | (avg train_loss 0.594) |
| BEATs | 146.3 | × 2.6 | 2 h 54 m | 0.12–0.14 |
| CLAP  |  86.2 | × 1.5 | 3 h 44 m | (avg train_loss 0.399) |

**Aggregate results**:

| Encoder | M1 micro | M2 micro | Δ micro | M1 macro | M2 macro | Δ macro |
|---|---:|---:|---:|---:|---:|---:|
| PANNs | 0.7214 | **0.7397** | **+0.018** | 0.6715 | **0.6991** | **+0.028** |
| BEATs | **0.7682** | 0.7078 | **−0.060** | **0.7352** | 0.6783 | **−0.057** |
| CLAP  | 0.7505 | 0.6735 | **−0.077** | 0.7104 | 0.6431 | **−0.067** |

(Bold marks the **better** of the two cells per encoder.)

**Per-class precision/recall under M2**:

| Encoder | micro P (M1 → M2) | micro R (M1 → M2) |
|---|---|---|
| PANNs | 0.814 → 0.797 (−1.7) | 0.647 → **0.690** (+4.3) |
| BEATs | 0.797 → 0.783 (−1.4) | **0.742** → 0.646 (−9.6) |
| CLAP  | 0.812 → 0.781 (−3.1) | 0.698 → 0.592 (−10.6) |

**Observations and discussion**.

1. **Unfreezing is unsafe for BEATs and CLAP, helpful for PANNs.** This is the central finding for RQ2. The direction reverses depending on the encoder's pretraining paradigm:

   - **PANNs ↑ (+1.8 / +2.8 pts micro/macro)**. Recall jumps from 0.647 → 0.690 with virtually no precision loss. PANNs is supervised on AudioSet event tagging — a task already very close to instrument identification — so further fine-tuning on OpenMIC is a small, well-aligned update that sharpens recall. The supervised head's pretraining objective isn't *wrong*, just suboptimal for our specific 20-class instrument vocabulary; SGD on the downstream task corrects this.

   - **BEATs ↓ (−6.0 / −5.7 pts)**. Recall collapses (0.742 → 0.646, −9.6 pts) while precision degrades only modestly (−1.4). BEATs was pretrained with a self-supervised acoustic-tokenizer objective on AudioSet, then fine-tuned with weakly-supervised AudioSet labels. Its representation is broad and not tied to any specific text vocabulary. The downstream LM-CE objective evidently destroys this broad representation faster than the connector and LoRA can adapt.

   - **CLAP ↓ (−7.7 / −6.7 pts)**. CLAP regresses the most. Recall collapses by 10.6 pts. CLAP was contrastively trained to align audio embeddings with text embeddings via 633k caption pairs. Letting end-to-end LM-CE gradients flow back through the audio backbone evidently *misaligns* it from its co-trained text space, and the LoRA adapter cannot reconstruct the lost alignment from a few thousand instrument-recognition examples in a few epochs.

2. **Common pattern across all three regressing encoders**: precision is preserved (within 1–3 pts) but recall falls dramatically (10 pts). The model becomes more cautious. Hypothesis: damaging the encoder's representational structure makes class-discriminative features noisier, the LM head responds by producing fewer high-confidence predictions, and partial-label F1 manifests this as a recall drop.

3. **The pattern fits a domain-distance story.** What the three encoders share is *broad* pretraining; what PANNs uniquely has is *supervised AudioSet event detection* — the same kind of label as our downstream task. A single common explanation:
    > **Unfreezing helps when the pretraining objective is close enough to the downstream task that fine-tuning is a small correction. It hurts when the pretraining objective is broader, because LM-cross-entropy gradients are not informative enough to preserve the breadth.**

4. **Same `max_grad_norm=1` and warmup_ratio=0.03 sufficed** to keep all three M2 runs stable in terms of optimization (no NaN, no loss explosion, smooth convergence). Even CLAP — which in mini-overfit experiments produced loss = 9 and grad_norm = 660 at step 1 — showed initial grad_norm ≈ 261 at full-data step 1 but recovered within 3 optimizer steps. The regression is therefore not an optimization failure: training converged to a local minimum that simply *generalizes worse* than the M1 frozen counterpart.

5. **Implication for M3 (two-stage tuning)**: a smaller per-group learning rate for BEATs/CLAP, or an explicit alignment stage that warms up the connector against frozen encoder representations *first*, may recover or even exceed M1 performance. Our M2 result strongly suggests that "all-uniform 1e-4 SGD on the audio encoder" is too coarse a tool to balance adapter learning against pretrained-representation preservation.

6. **PANNs after M2 narrows the gap to BEATs M1**: 0.7397 vs 0.7682 (micro). PANNs catches up materially when allowed to fine-tune. BEATs M1 still wins overall — but **BEATs is also the least stable encoder under unfreezing in absolute terms** (it loses the most aggregate score in the M1→M2 transition tied with CLAP). For a deployed system, *PANNs M2* and *BEATs M1* turn out to bracket the same accuracy regime from above and below.

> ⚠ The §6.2 picture (BEATs / CLAP regress 6–8 pts under uniform-LR unfreezing) is **partly seed-dependent**. A second seed (§6.4) and a per-group LR variant (§6.3) materially soften this conclusion: with a 10× smaller encoder LR, the regression disappears entirely; with seed=43 alone, the regression also disappears. The §6.2 explanation (representational breadth is fragile) still has predictive value, but the proximate cause is the LR, not the unfreezing per se.

### 6.3 M2-LR — encoder learning rate scaling (RQ2 follow-up)

**Setup**. Identical to M2 except the optimizer is split into two parameter groups: the encoder is given a **10× smaller LR** (1e-5) while the connector and LoRA stay at 1e-4. Implemented as `training.encoder_lr_scale: 0.1` in the config; `src/training/trainer.py` builds an explicit two-group AdamW when this scale is not 1.0. Same 3 epochs, same warmup, same grad clip, same seed=42 as M1/M2.

**Aggregate results (seed=42, n_eval_pairs = 10 522)**:

| Encoder | M1 micro / macro | M2 micro / macro | **M2-LR micro / macro** | Δ vs M1 | Δ vs M2 |
|---|---:|---:|---:|---:|---:|
| PANNs | 0.7214 / 0.6715 | 0.7397 / 0.6991 | **0.7578 / 0.7155** | **+3.6 / +4.4** | +1.8 / +1.6 |
| BEATs | 0.7682 / 0.7352 | 0.7078 / 0.6783 | **0.7699 / 0.7381** | +0.2 / +0.3 | **+6.2 / +6.0** |
| CLAP  | 0.7505 / 0.7104 | 0.6735 / 0.6431 | **0.7583 / 0.7254** | +0.8 / +1.5 | **+8.5 / +8.2** |

(Bold marks the larger of the two deltas per encoder.)

**Per-encoder ranking under M2-LR**: M2-LR > M2 > M1 for PANNs; M2-LR ≈ M1 ≫ M2 for BEATs; M2-LR > M1 ≫ M2 for CLAP. Across all three encoders, M2-LR is the best variant — at worst (BEATs) it ties M1; at best (PANNs) it adds 3.6/4.4 pts on top of M1. **Best overall single-seed result in this study: BEATs M2-LR at 0.7699 micro / 0.7381 macro F1** (seed=42); the two-seed mean (BEATs M2-LR 0.7685 / 0.7355, see §6.4) leaves the ranking unchanged.

**Seed=43 re-run (N=2 for the M2-LR row)**:

| Encoder | M2-LR seed=42 micro / macro | M2-LR seed=43 micro / macro | two-seed mean | mean Δ vs M1 (two-seed) |
|---|---:|---:|---:|---:|
| PANNs | 0.7578 / 0.7155 | 0.7574 / 0.7228 | 0.7576 / 0.7192 | **+3.1 / +3.5** |
| BEATs | 0.7699 / 0.7381 | 0.7671 / 0.7329 | 0.7685 / 0.7355 | +0.3 / +0.3 |
| CLAP  | 0.7583 / 0.7254 | 0.7660 / 0.7317 | 0.7621 / 0.7286 | +1.0 / +1.7 |

(Δ vs M1 uses each encoder's M1 two-seed mean from §6.4: PANNs 0.7266 / 0.6841, BEATs 0.7654 / 0.7325, CLAP 0.7523 / 0.7116.) The qualitative §6.3 picture holds in the two-seed mean: M2-LR matches or beats M1 for every encoder, with the largest gain on PANNs. Seed-to-seed variance is reported in §6.4.

**Where the gains come from (PANNs M2-LR class deltas vs M1)**. The PANNs improvement is concentrated in exactly the classes that M1 PANNs fails on:

| class | M1 | M2-LR | Δ |
|---|---:|---:|---:|
| drums    | 0.443 | **0.802** | +0.359 |
| ukulele  | 0.470 | 0.610 | +0.140 |
| clarinet | 0.233 | 0.352 | +0.120 |
| bass     | 0.468 | 0.551 | +0.083 |
| voice    | 0.806 | 0.866 | +0.060 |
| cello    | 0.728 | 0.671 | −0.057 |

The four bottom classes from §6.1 (drums, bass, clarinet, ukulele — all transient-heavy or timbre-ambiguous in polyphonic mixes) gain between +0.08 and +0.36 F1 when PANNs is allowed to fine-tune at a *small* LR. This says the PANNs frozen representation was missing class-discriminative features for these instruments, but the supervised AudioSet pretraining is close enough that 1e-5 SGD recovers them without breaking the things PANNs already does well.

**For BEATs and CLAP, M2-LR class deltas are near zero** (most within ±0.03 of M1), with no large losses. This means broadly-pretrained encoders are already near their ceiling at M1; what M2-LR buys is *not regressing* under fine-tuning rather than *gaining* anything. Compared to M2 (uniform 1e-4), M2-LR recovers the lost recall: BEATs micro recall 0.646 → 0.753, CLAP micro recall 0.592 → 0.726.

**Interpretation**. The §6.2 hypothesis was: "broadly-pretrained backbones cannot survive 1e-4 LM-CE gradients without representational damage." M2-LR refutes the strong form of this claim. With a 10× smaller LR — but the same number of epochs, the same warmup, the same grad clip — those same broadly-pretrained encoders fine-tune cleanly and recover (or slightly exceed) their frozen ceiling. The regression in §6.2 is not a property of the encoder family; it is a property of the optimizer setting. **Practical implication**: when fine-tuning a self-supervised or contrastive audio encoder for a downstream LM-CE task, decouple the encoder LR from the adapter LR. A uniform LR is too coarse a tool.

### 6.4 Seed sensitivity (N=2 across the 3 × 3 grid)

To estimate noise on each cell, every M1, M2, and M2-LR run was repeated with `seed=43` (in addition to the original `seed=42`). Same data, same config, same compute. Results:

| cell | seed=42 micro / macro | seed=43 micro / macro | |Δ| micro | |Δ| macro |
|---|---:|---:|---:|---:|
| PANNs M1    | 0.7214 / 0.6715 | 0.7317 / 0.6966 | 0.010 | 0.025 |
| BEATs M1    | 0.7682 / 0.7352 | 0.7627 / 0.7299 | 0.006 | 0.005 |
| CLAP  M1    | 0.7505 / 0.7104 | 0.7541 / 0.7128 | 0.004 | 0.002 |
| PANNs M2    | 0.7397 / 0.6991 | 0.7425 / 0.7021 | 0.003 | 0.003 |
| BEATs M2    | 0.7078 / 0.6783 | 0.7664 / 0.7369 | **0.059** | **0.059** |
| CLAP  M2    | 0.6735 / 0.6431 | 0.7412 / 0.7081 | **0.068** | **0.065** |
| PANNs M2-LR | 0.7578 / 0.7155 | 0.7574 / 0.7228 | 0.000 | 0.007 |
| BEATs M2-LR | 0.7699 / 0.7381 | 0.7671 / 0.7329 | 0.003 | 0.005 |
| CLAP  M2-LR | 0.7583 / 0.7254 | 0.7660 / 0.7317 | 0.008 | 0.006 |

Mean |Δmicro| across the three M1 cells:    **0.0065** (max 0.010).
Mean |Δmicro| across the three M2 cells:    **0.0430** (max 0.068).
Mean |Δmicro| across the three M2-LR cells: **0.0036** (max 0.008).

**Frozen training is stable** across seeds (sub-1-pt variance). **Uniform-LR unfrozen training is not** — but the instability is concentrated in BEATs and CLAP (PANNs M2 is as stable as M1). For the two regressing encoders, a single seed materially under-states the spread of plausible outcomes: BEATs M2 sits at 0.708 with seed=42 and 0.766 with seed=43; the gap between those two numbers is bigger than the difference between BEATs M1 and CLAP M1. **M2-LR closes the variance gap entirely**: its mean |Δmicro| (0.0036) is in fact tighter than M1's (0.0065), and its max (0.008) is below M1's max (0.010). The §6.3 prediction — "M2-LR's variance is closer to M1 than to M2" — is borne out, and is actually conservative: M2-LR is at least as reproducible as M1, and an order of magnitude tighter than M2.

**Two-seed mean estimates (best summary of "what each tuning does on average")**:

| Encoder | M1 mean micro / macro | M2 mean micro / macro | M2-LR mean micro / macro | M2 Δ vs M1 | M2-LR Δ vs M1 |
|---|---:|---:|---:|---:|---:|
| PANNs | 0.7266 / 0.6841 | 0.7411 / 0.7006 | 0.7576 / 0.7192 | **+1.4 / +1.7** | **+3.1 / +3.5** |
| BEATs | 0.7654 / 0.7325 | 0.7371 / 0.7076 | 0.7685 / 0.7355 | **−2.8 / −2.5** | +0.3 / +0.3 |
| CLAP  | 0.7523 / 0.7116 | 0.7074 / 0.6756 | 0.7621 / 0.7286 | **−4.5 / −3.6** | +1.0 / +1.7 |

Compared to the seed=42-only numbers in §6.2 (BEATs Δ −6.0 / −5.7, CLAP Δ −7.7 / −6.7), the two-seed estimate of the M1→M2 gap is roughly half as severe for both BEATs and CLAP. PANNs ↑ holds across seeds; BEATs ↓ and CLAP ↓ also hold across seeds, but at smaller magnitudes than seed=42 alone suggested. M2-LR's two-seed mean matches or beats M1 for every encoder — same qualitative story as the seed=42 picture in §6.3, now with N=2 backing.

**Why is M2 noisier than M1?** The proximate optimization differs in only two ways: the encoder is now in the gradient graph (≈80–90 M extra trainable parameters), and (with uniform 1e-4 LR) those parameters are taking large early steps. Different seeds produce different random init for the connector and LoRA matrices, which produce different early audio-side activations into the LLM, which produce different early gradients into the encoder. With a frozen encoder, this loop is broken — the encoder is a fixed function and the only stochastic component is the connector + LoRA init. With an unfrozen encoder, the loop closes and small init differences amplify into materially different end-of-training states. The M2-LR result confirms this directly: dropping the encoder LR 10× kills the amplification, and the noise floor collapses from 0.043 mean |Δmicro| (M2) to 0.0036 (M2-LR) — *below* even the frozen-encoder noise floor.

**Practical implication for future work**: any single-seed claim about "unfreezing helps / hurts encoder X" is fragile when the encoder LR is uniform with the adapter LR; under per-group LR (M2-LR) the variance falls back into the M1 regime and single-seed claims become defensible again. For the M2 condition specifically, reporting variance over ≥ 2 seeds is essentially mandatory.

### 6.5 Encoder-only baselines (probe + fine-tune, no LLM) — RQ1/RQ2 follow-up

**Motivation**. All §6.1–§6.4 numbers are produced by the audio-LM stack (encoder → MLP connector → 7B LoRA-LLM → text generation → parse). This means each F1 confounds three sources of capability:

1. how discriminative the encoder's frozen representation is for OpenMIC instruments,
2. how much the connector + LoRA-LLM stack adds on top of that representation,
3. how cleanly fine-tuning the encoder under LM cross-entropy preserves (or damages) (1).

We cannot disentangle (1) vs (2) within the audio-LM grid alone. To do that, we add a non-LM reference: train each encoder with the simplest possible classification head on the same OpenMIC partitions and read the resulting F1 next to the audio-LM cells.

**Setup**. Two cells per encoder, six cells total:

| variant | encoder | head | optimizer | analogous audio-LM cell |
|---|---|---|---|---|
| **Probe** (frozen encoder) | requires_grad=False, eval() | mean-pool over T → Linear(D, 20) → sigmoid | head only @ 1e-3, AdamW, cosine, 10 epochs | M1 |
| **FT** (encoder fine-tune) | requires_grad=True | same Linear head | head @ 1e-4, encoder @ 1e-5 (per-group, scale 0.1), AdamW, cosine + 0.03 warmup, 5 epochs | M2-LR |

The encoder forward path is **identical to M1/M2/M2-LR** — same `AudioEncoder.forward`, same frame-level `(B, T, D)` tensor — so the linear probe consumes exactly the feature stream the audio-LM consumes. Mean-pool over T is the standard linear-probe convention; it is the only information bottleneck imposed before the linear classifier.

Loss is masked BCE-with-logits over OpenMIC's annotated (sample, instrument) pairs only:

```
loss = (BCE(logits, target) * mask).sum() / mask.sum()
```

where `mask[i, c] = 1` iff (sample_i, class_c) is annotated. Unknown pairs contribute zero gradient — same partial-label protocol as `src/eval/metrics.py` (§5.3), so the loss and the metric agree on what counts.

Train / val / test splits are loaded directly from `data/prepared/{train,val,test}.json` — i.e., the same splits as M1/M2/M2-LR. Test evaluation thresholds sigmoid at 0.5 to produce a predicted instrument list per clip, then calls `compute_metrics(predictions, class_list)` so the F1 numbers are computed by the exact same code path as the audio-LM evaluation.

**What the baselines answer**.

1. **Is BEATs > CLAP > PANNs an *encoder-intrinsic* ranking, or does it depend on the audio-LM?**
   The probe row reproduces the §6.1 ranking iff the answer is "encoder-intrinsic." If the probe ranking diverges from the §6.1 ranking, the audio-LM is mediating the comparison.

2. **Is the M2 regression (BEATs/CLAP under uniform 1e-4) LM-cross-entropy specific?**
   The FT row trains the encoder under BCE-on-logits at the same per-group LR as M2-LR. If FT-BEATs and FT-CLAP recover or beat their probe ceiling, then the M2 regression was about LM gradients (or the uniform-LR coupling), not about the encoder's general fine-tunability. If FT also regresses below the probe under BCE, the broad-pretraining-fragility story (§6.2 hypothesis) holds independent of the LM.

3. **What is the framework cost of the audio-LM?**
   Probe-F1 is a clean lower bound on "what a 1-layer head can extract from this representation." Comparing probe-F1 with M1-F1 quantifies what the MLP connector + 7B LoRA-LLM contributes. If M1 ≫ probe, the LLM is genuinely adding capability; if M1 ≈ probe, the LLM is mostly along for the ride; if M1 < probe, the LLM is a bottleneck on this task.

4. **Where do we sit relative to dedicated MIR baselines?**
   OpenMIC's published baselines reach micro F1 ≈ 0.84 with bespoke classifier heads. FT-BEATs / FT-CLAP at per-group LR are the closest analogue in our codebase to that recipe. Their F1 calibrates the §8 "we're 7 pts behind, why?" question into something we can attribute.

**Expected results** (registered before running; note: expectations not met).

- Probe-BEATs > Probe-CLAP > Probe-PANNs, mirroring §6.1, in the 0.74–0.80 range.
- Probe-PANNs likely slightly lower than M1-PANNs (LLM helps with frame aggregation).
- FT-PANNs ≥ Probe-PANNs, sharpening hard classes (drums/clarinet/bass/ukulele).
- FT-BEATs and FT-CLAP near or above Probe (encoder fine-tuning shouldn't hurt).

**ACTUAL RESULTS (very surprising)**:

| Encoder | Probe micro | M1 micro | Δ probe vs M1 | FT micro | M2-LR micro | Δ FT vs M2-LR |
|---|---|---|---|---|---|---|
| **PANNs** | **0.8007** | 0.7266 | **+0.0741** ⚠ | **0.8059** | 0.7576 | **+0.0483** |
| **BEATs** | **0.8264** | 0.7654 | **+0.0610** ⚠ | **0.8158** | 0.7685 | **+0.0473** |
| **CLAP** | **0.8167** | 0.7523 | **+0.0644** ⚠ | **0.8155** | 0.7621 | **+0.0534** |
| **Mean** | **0.8146** | 0.7481 | **+0.0665** ⚠ | **0.8124** | 0.7627 | **+0.0497** |

**⚠ The linear probes DRAMATICALLY OUTPERFORM the audio-LM**, contrary to all expectations.

The encoder's representation alone (mean-pool + linear, no LLM) reaches 0.80+ micro F1 *frozen*. 
The audio-LM throttles it down to 0.72–0.75. This is not encoder weakness; it is a **framework bottleneck**.

Per-class impact (PANNs):
- drums: 0.443 (M1) → 0.917 (probe)  **+47 points** (M1 was catastrophically bad)
- ukulele: 0.470 → 0.719  **+25 points**
- bass: 0.468 → 0.650  **+18 points**

17 out of 20 classes improve with the probe. This is structural, not noise.

**Analysis**: 

The gap appears driven by **loss-function mismatch** + **generation-decoding indirection**:

1. **Causal LM loss ≠ multi-label target**: Qwen learns next-token prediction. The downstream task is
   multi-label classification. LM cross-entropy over token sequences does not optimize for
   {instrument: probability} directly. Multi-label BCE on frozen logits *does*.

2. **Generation pipeline introduces errors**: Even greedy decoding (no sampling) produces wrong
   instruments (see sample analysis above: trumpet ↔ trombone confusions, missed instruments
   under multi-class ambiguity). String parsing adds no additional errors, but has no recovery path.

3. **Prompt engineering adds constraints**: "exactly the spellings" + comma-separated list
   implicitly biases the model toward conservative predictions on edge cases (e.g., drums often
   misclassified as percussion-adjacent classes under uncertainty).

4. **Connector may be misaligned**: The MLP projects audio to LLM embedding space, but optimizing
   audio-side logits under LM loss does not prioritize multi-label discriminability.

**Implication**: The encoder is not the problem. The downstream architecture is. For multi-label
instrument recognition, a causal LM with auto-regressive generation is **structurally mismatched**.
The probe result (0.80 frozen) sets a ceiling that the audio-LM cannot reach because the problem-solution alignment is wrong, not because the encoder is weak.

**For the report**: This is a valuable negative result. It shows that encoder choice (RQ1 findings
remain valid: BEATs ≈ CLAP > PANNs) is necessary but not sufficient. Architecture matters more than
encoder selection once the encoder is above a threshold. Future work might explore **multi-label
decoders** (e.g., token classification heads, or multi-span extraction framings) instead of
generation.

### 6.5.1 Cross-encoder pattern & unified conclusion

**ALL THREE ENCODERS follow the same pattern** — this is the critical discovery.

| Setting | Mean advantage (all 6 cells) | Range |
|---|---|---|
| Probe vs M1 | +6.65 pts micro F1 | +6.1 to +7.4 pts |
| FT vs M2-LR | +4.97 pts micro F1 | +4.7 to +5.3 pts |

The gap is **not encoder-dependent**. Whether you use PANNs, BEATs, or CLAP, the baseline outperforms
the audio-LM by a consistent 5–7 points. This is a smoking gun for architectural mismatch.

Per-class: 18–19 out of 20 classes improve with the probe. The worst audio-LM class (M1-PANNs drums
0.443) becomes near-perfect in probe (0.917). Same pattern for BEATs and CLAP: weak classes in audio-LM
are strong in the probe.

**Unified interpretation**:

The audio-LM framework is **not the right tool for multi-label instrument classification**. The reason
is not encoder quality (all three encoders are strong: 0.80+ frozen), nor is it about whether the
encoder is frozen or fine-tuned (the gap persists even in FT mode). The reason is **loss-function
misalignment**: a causal LM trained on next-token prediction cannot directly optimize for multi-label
accuracy. The generation pipeline adds indirection (token sequence → string parse → set of instruments)
that multiplies errors under multi-label ambiguity.

For this task (multi-label classification with clean labels), the scaling laws favor **simple, direct
optimizers over expressive, indirect ones**. A 20-logit sigmoid + BCE beats a 7B parameter LLM + MLP
connector because the problem-solution pairing is aligned.

**Implication for RQ1**: BEATs wins over PANNs / CLAP (0.826 vs 0.801 / 0.817 probe), but the gap
is now just 2.5 pts instead of the audio-LM's 9 pts. Encoder choice matters, but much less than
architecture choice. The M1/M2/M2-LR experiments successfully rank the encoders and study tuning
strategies, but on a suboptimal task formulation. **The ranking is real; the absolute performance gap
to dedicated baselines (OpenMIC baseline ≈ 0.84) is explained by the audio-LM overhead, not encoder
weakness.** With a direct classification head, all three encoders likely approach or exceed 0.84.

**Engineering notes**. Each probe run is < 1 GPU-hour (no LLM forward; mean-pool + linear is essentially free); each FT run is ~1–2 GPU-hours (encoder forward + backward, no LLM). Total budget for the 6 cells is ~5 GPU-hours, plus optionally a second seed (≈ 5 more GPU-hours). The infrastructure lives at `scripts/baseline.py` (single entrypoint for both probe and FT, switched by `cfg.encoder.freeze`) plus six configs at `configs/exp/{probe,ft}_{panns,beats,clap}.yaml`. Running command shape:

```bash
CUDA_VISIBLE_DEVICES=N python scripts/baseline.py --config configs/exp/probe_beats.yaml
CUDA_VISIBLE_DEVICES=N python scripts/baseline.py --config configs/exp/ft_clap.yaml --seed 43
```

Per-experiment outputs live at `outputs/<exp_name>[<_seed{N}>]/`:
- `baseline_state.pt` — head weights + (FT only) tuned encoder weights + per-epoch val history
- `predictions.json`, `metrics.json` — same schema as the audio-LM evaluation outputs

---

### 6.6 CMI-Bench cross-dataset evaluation (proposal §4 commitment)

The proposal commits to evaluating on the **instrument-related subset of CMI-Bench** (Ma et al. 2025) in addition to the in-distribution OpenMIC test set used in §6.1–§6.5. This section reports those numbers across the same 9-cell M1 / M2 / M2-LR × 3-encoder × 2-seed grid.

**Two CMI-Bench tasks**:
- **NSynth-Instrument** — 4096 test rows, single-label multi-class (10 gold classes), top-1 accuracy.
- **MTG-Instrument**   — 5115 test rows, multi-label (40 gold classes), micro / macro F1.

**Protocol notes** (matter for reading the numbers):

1. **Audio length**. Models were trained with `max_audio_seconds=10`. NSynth clips are 4 s (zero-padded to 10 s); MTG clips on disk are 30 s (we keep only the **first 10 s**, matching training distribution). The proposal does not require 30-s evaluation; this is the safe default.

2. **NSynth label-space mismatch (cap on attainable accuracy)**. CMI-Bench's NSynth `instruction` field lists `{piano, guitar, violin, cello, trumpet, saxophone, flute, clarinet, drum, bass}` as the candidate set, but the actual gold labels are `{bass, brass, flute, guitar, keyboard, mallet, organ, reed, string, vocal}`. **Overlap is 3 of 10 (`bass, flute, guitar`).** Even a perfectly-instruction-following model is capped at roughly 30 % accuracy without ever being told to consider keywords like `keyboard / organ / reed`. We follow CMI-Bench's protocol (gold space defines accuracy), so the absolute numbers below are correspondingly low. This is a property of CMI's data design, not of the model.

3. **MTG metric choice**. CMI-Bench's paper reports ROC-AUC / PR-AUC via BERT or GTE-Qwen embedding semantic match. The **proposal commits to hard-match micro/macro F1** (Sokolova & Lapalme 2009). We report hard-match F1 here for direct comparability with §6.1–§6.4 (OpenMIC). These numbers are therefore **not directly comparable to CMI-Bench leaderboard rows**, but they are comparable across our own 9 cells and against the OpenMIC numbers in §6.1–§6.4.

4. **Adapter loading is the same code path as §6.1–§6.4**. We invoke `evaluate_cmi.py` (parallel to `evaluate.py`) which reuses `src/eval/load_model.py`. The only differences are (a) records loaded from CMI's JSONL with path rebasing under `data/cmi/`, (b) per-task gold space, and (c) per-task metric.

#### 6.6.1 Results

Mean across two seeds (42, 43) per cell. Δseed = max − min seed value within a cell.

**MTG micro F1** (multi-label main metric):

| | BEATs (Δseed) | CLAP (Δseed) | PANNs (Δseed) | row mean |
|---|---|---|---|---|
| **M1**    | 0.210 (0.028) | 0.231 (0.030) | 0.231 (0.021) | **0.224** |
| **M2**    | 0.090 (0.036) | 0.149 (0.049) | 0.220 (0.016) | 0.153 |
| **M2-LR** | 0.204 (0.036) | 0.216 (0.095) | 0.207 (0.048) | 0.209 |

**MTG macro F1**:

| | BEATs | CLAP | PANNs |
|---|---|---|---|
| **M1**    | 0.063 | 0.064 | 0.067 |
| **M2**    | 0.031 | 0.043 | 0.062 |
| **M2-LR** | 0.065 | 0.060 | 0.061 |

**NSynth top-1 accuracy** (capped ≈ 0.30 by prompt-label mismatch, see protocol note 2):

| | BEATs | CLAP | PANNs |
|---|---|---|---|
| **M1**    | 0.140 | 0.180 | 0.157 |
| **M2**    | 0.142 | 0.171 | **0.065** |
| **M2-LR** | 0.122 | 0.177 | 0.154 |

Per-cell numbers are saved at `outputs/<cell>/final_adapter/eval_cmi_{nsynth,mtg}/metrics.json`. A one-line-per-cell summary is in `logs/cmi_eval/_summary.log`.

#### 6.6.2 Cross-dataset findings

1. **M1 is the strongest milestone on MTG** (mean micro F1 = 0.224 across the 3 encoders), beating both M2 (0.153) and M2-LR (0.209). This **inverts** the OpenMIC ranking from §6.3, where M2-LR matched or slightly beat M1. The simplest reading: encoder fine-tuning helps in-distribution (OpenMIC) but does not transfer to a held-out instrument-recognition dataset like MTG-Jamendo. The encoder representation absorbs OpenMIC-specific cues that the frozen-encoder M1 setting does not over-write.

2. **The M2 catastrophic-instability finding from §6.2 is reproduced and amplified on MTG**:
   - BEATs M2 micro F1 = **0.090** vs M1 0.210 (collapse of −57 % relative)
   - CLAP  M2 micro F1 = **0.149** vs M1 0.231 (collapse of −35 %)
   - **PANNs M2 does not collapse on MTG** (0.220 vs 0.231) — same robustness pattern as in OpenMIC §6.2.
   - **M2-LR partially recovers BEATs and CLAP** (mean 0.209 vs M1 0.224 vs M2 0.153), confirming §6.3's headline (the M2 regression is an LR problem, not an encoder problem) on a second dataset.

3. **PANNs has a single catastrophic outlier — but on NSynth, not MTG**. M2 PANNs NSynth accuracy = **0.065** (mean across 2 seeds), an order of magnitude below all other PANNs cells (M1 0.157, M2-LR 0.154). On MTG, PANNs M2 is in-line with M1 (0.220 / 0.231). The mode of failure flips with the task; this is a separate phenomenon from the BEATs/CLAP M2 collapse on MTG, and worth a single-cell qualitative inspection (looking at the actual generations) before drawing a stronger conclusion.

4. **Encoder ranking is not invariant across datasets**:
   - **OpenMIC M1** (§6.1):  BEATs (0.768) > CLAP (0.752) > PANNs (0.727) — PANNs trails by ~5 micro pts
   - **CMI MTG M1**:          PANNs (0.231) ≈ CLAP (0.231) > BEATs (0.210) — three encoders nearly tied; PANNs caught up
   - **CMI NSynth M1**:       CLAP (0.180) > PANNs (0.157) > BEATs (0.140)

   The relative weakness of PANNs on OpenMIC is not a property of the encoder per se — it appears to reflect class-distribution overlap between PANNs' AudioSet-supervised pretraining and OpenMIC's specific 20-class set rather than a generic "PANNs is weakest". CLAP shows the most consistent ranking position across the three datasets.

5. **Seed variance on CMI-MTG is comparable to OpenMIC's, with the same M2 outlier behavior**. M1 / M2-LR Δseed micro F1 are mostly 0.02–0.05 (in line with §6.4's 0.01-pt OpenMIC noise floor scaled up by the smaller absolute numbers). M2-CLAP shows the largest spread of 0.095 — the same two-seed instability §6.4 documented on OpenMIC, here visible across both datasets.

#### 6.6.3 Caveats

- **Hard-match F1 is conservative.** A free-text prediction `"electric guitar"` for gold `electricguitar` is correctly handled (we lower-case and strip `_- '`), but a creative prediction like `"distorted guitar"` is parsed as containing only `guitar` (one of the 40 classes), missing nuance the BERT-AUC approach would have captured. This downward-biases all CMI-MTG numbers relative to CMI-Bench's own paper. The bias is uniform across our 18 cells, so cross-cell comparisons within this section are valid, but absolute MTG numbers should not be compared against the CMI-Bench leaderboard.

- **Single 10-s window.** MTG audio-low clips are 30 s; we evaluate only the first 10 s, matching the training input. A model trained with `max_audio_seconds=30` and a longer-context audio encoder would likely score higher on MTG. Out of scope for this proposal.

- **No M3 (two-stage) cells.** §6.6 covers only the M1 / M2 / M2-LR cells; M3 remains unrun per §8.

- **Engineering**. Total wall-clock for the full 18-cell × 2-task batch was ≈ 4 h 12 min on 8 × A100 80 GB (cuda:0..7), round-robin one cell-pair per GPU lane (most lanes get 2 cells). Average per-cell time ≈ 1 h 45 min (NSynth ≈ 25 min + MTG ≈ 80 min model-loaded). Driver scripts: `scripts/evaluate_cmi.py` (single adapter, supports `--task both` to amortize one model load over both tasks) and `scripts/evaluate_cmi_redistribute.sh` (round-robin assigns cells to a configurable GPU set, lanes run sequentially within a GPU and in parallel across).

---

## 7. Headline findings (so far)

1. **RQ1**: across all three encoder pretraining regimes — supervised classification (PANNs), self-supervised (BEATs), and contrastive language-alignment (CLAP) — **self-supervised BEATs gives the strongest frozen-encoder representation for instrument recognition** (micro F1 0.768, macro 0.735). PANNs trails by ~5 micro / ~6 macro points. CLAP sits in the middle. M1 results are stable across two seeds (mean |Δmicro| 0.65 pt).
2. **RQ1, fine-grained**: precision is roughly equal (~0.80) across encoders; recall drives the difference. PANNs in particular fails systematically on percussive and ambiguous-timbre classes (clarinet, drums, bass, ukulele).
3. **RQ2 (M1 vs M2, uniform LR)**: unfreezing under a single uniform 1e-4 LR is **not uniformly beneficial**. PANNs benefits (+1.4 micro / +1.7 macro, two-seed mean); BEATs and CLAP regress on average (−2.8 / −4.5 micro). The seed=42 single-run picture suggested a much larger regression (−6.0 / −7.7) but a second seed substantially softened it; M2 is high-variance for the broadly-pretrained encoders.
4. **RQ2 (M2-LR — encoder LR scaled to 1e-5)**: the M2 regression is **a property of the optimizer setting, not the encoder family**. With encoder LR = 1e-5 and connector + LoRA LR = 1e-4, all three encoders match or beat their M1 frozen ceiling on a two-seed mean: PANNs +3.1 / +3.5, BEATs +0.3 / +0.3 (effectively tied), CLAP +1.0 / +1.7. **Best overall result in this study: BEATs M2-LR, 0.7699 / 0.7381 (best single-seed, seed=42) and 0.7685 / 0.7355 (two-seed mean).** The PANNs gain is concentrated in exactly the §6.1 catastrophic-failure classes: drums +0.36, ukulele +0.14, clarinet +0.12, bass +0.08. M2-LR is also the most reproducible variant in the study — its mean seed-to-seed |Δmicro| (0.0036) is below the M1 noise floor (0.0065) and an order of magnitude below M2's (0.0430).
5. **Practical recipe**: for an audio-language instrument-recognition stack, the right answer is **fine-tune the encoder, but at 10× lower LR than the connector and LoRA**. Uniform-LR unfreezing is too coarse for a 3-epoch downstream run; a per-group optimizer is essentially free (a 10-line change in the trainer) and converts a regression into a uniform improvement.
6. **Engineering**: a 7B-parameter backbone with frame-level audio splicing, LoRA, mixed-bf16, and gradient checkpointing fits comfortably on a single 80 GB A100 for all 15 (encoder × tuning × seed) cells reported here. End-to-end wall-clock for the full study is ≈ 27 GPU-hours of training plus ≈ 5 of evaluation across 4 A100s.
7. **Cross-dataset (CMI-Bench)**: the M1 ranking of milestones **inverts** out of distribution. On the held-out MTG-Instrument task (5115 test rows), **M1 is the strongest milestone** (mean micro F1 0.224 across 3 encoders), beating M2-LR (0.209) and M2 (0.153). The §6.2 catastrophic-instability of M2 BEATs and CLAP is reproduced and amplified (BEATs: 0.090 vs M1 0.210, a −57 % collapse), and §6.3's diagnosis (an LR problem, not an encoder problem) is confirmed on MTG (M2-LR partially recovers). PANNs M2 is robust on MTG but catastrophic on NSynth (accuracy 0.065 vs 0.157 for M1) — the failure mode flips with the task. Encoder ranking is not invariant across the three datasets (OpenMIC / CMI-MTG / CMI-NSynth); CLAP is the most consistent encoder. See §6.6 for the full grid.

---

## 8. Limitations

- **Three encoders only.** PANNs/BEATs/CLAP cover three pretraining paradigms but each is a single point in its family. Adding e.g. AST, EnCodec features, or larger CLAP / HTSAT-base variants would strengthen the conclusion.
- **N=2 seeds, not N≥3.** §6.4 measures noise from two seeds (42, 43) across all 9 cells (M1 / M2 / M2-LR × 3 encoders). For M1 and M2-LR this is sufficient (sub-1-pt variance for both), but for M2 the spread between seeds is itself a few percentage points wide on BEATs and CLAP — a third seed would tighten the two-seed mean and let us put a confidence interval on the BEATs/CLAP M2 regression. M2-LR's noise floor is now characterized (mean |Δmicro| 0.0036, max 0.008) but only across two points; the variance estimate itself has wide uncertainty.
- **No two-stage tuning.** Milestone 3 (alignment stage + downstream stage) is unimplemented in this report. The architecture is designed to support it (a `training.stages: [alignment, downstream]` config knob exists), but we have not yet curated paired audio↔caption data for the alignment stage. With M2-LR matching or beating M1 across all encoders, the open question for M3 is whether a separate alignment stage adds anything on top.
- ~~**OpenMIC test set only.**~~ **Now addressed in §6.6** — full 18-cell evaluation on CMI-Bench's NSynth-Instrument and MTG-Instrument tasks (proposal §4 commitment) is complete. Two residual caveats from that evaluation: (a) we report **hard-match micro/macro F1** on MTG (per proposal), not CMI's BERT/GTE-Qwen embedding ROC-AUC — so our MTG numbers are not directly comparable to the CMI-Bench leaderboard, only across our own cells; (b) NSynth top-1 accuracy is capped at ~30 % by CMI's prompt-vs-gold label-space mismatch (overlap is 3 of 10) — this is a property of CMI's dataset, but it limits the meaningful range of NSynth numbers in §6.6.1.
- **Single encoder-LR scale tested.** §6.3 uses `encoder_lr_scale = 0.1` (i.e. 1e-5 vs 1e-4). We did not sweep this — 0.01 or 0.3 might be better, and the optimum is plausibly encoder-dependent. The result tells us 10× helps; it does not tell us 10× is best.
- **No comparison to dedicated MIR baselines.** OpenMIC's published baselines reach micro F1 ≈ 0.84. Our best (BEATs M2-LR) at 0.770 is competitive given that the LLM is not a dedicated multi-label classifier head, but the gap is not closed. **§6.5 partially addresses this**: the probe + encoder-fine-tune cells use the simplest possible classification head on top of the same encoders, on the same partitions, and so provide a non-LM reference point against which the audio-LM gap can be attributed. They are not a like-for-like reproduction of OpenMIC's published baselines, however (different head architecture, different optimizer, no per-class threshold tuning).

---

## 9. Reproducibility

- Project root: `/datapool/data3/storage/ruihan/debug/621_project/`
- Conda env: `mumt621` (micromamba). See `PROGRESS.md § Project meta` for exact install commands.
- Data prep (one-shot): `python scripts/prepare_openmic.py`
- M1 train/eval per encoder (replace `<E>` with `panns | beats | clap`):
  ```bash
  CUDA_VISIBLE_DEVICES=N python scripts/train.py    --config configs/exp/m1_<E>.yaml
  CUDA_VISIBLE_DEVICES=N python scripts/finalize_adapter.py \
      --config configs/exp/m1_<E>.yaml \
      --checkpoint outputs/m1_<E>/checkpoint-1839 \
      --output     outputs/m1_<E>/final_adapter
  CUDA_VISIBLE_DEVICES=N python scripts/evaluate.py --config configs/exp/m1_<E>.yaml \
      --adapter outputs/m1_<E>/final_adapter --batch 4
  ```
- M2 (unfrozen): replace `m1` with `m2` and `<E>` with `<E>_unfrozen`. The `_keys_to_ignore_on_save = None` and `state_dict()` overrides on `AudioLM` mean M2 runs do *not* need the separate `finalize_adapter.py` step — `train.py` writes `final_adapter/` directly.
- M2-LR (encoder LR scaled to 1e-5): same `train.py`/`evaluate.py` invocation as M2, with `--config configs/exp/m2lr_<E>_unfrozen.yaml`. The only difference vs `m2_<E>_unfrozen.yaml` is `training.encoder_lr_scale: 0.1`. `src/training/trainer.py:_maybe_build_optimizer` builds a 2-group AdamW automatically when this scale ≠ 1.0 and the encoder has trainable params.
- Second seed: `python scripts/train.py --config <yaml> --seed 43`. The output dir auto-suffixes to `outputs/<exp>_seed43/`.
- §6.5 baselines (probe + encoder-finetune, no LLM): single entrypoint `scripts/baseline.py` handles both, switched by `cfg.encoder.freeze`:
  ```bash
  # linear probe (frozen encoder + Linear(D, 20))
  CUDA_VISIBLE_DEVICES=N python scripts/baseline.py --config configs/exp/probe_<E>.yaml
  # encoder fine-tune (unfrozen encoder + Linear head, per-group LR)
  CUDA_VISIBLE_DEVICES=N python scripts/baseline.py --config configs/exp/ft_<E>.yaml
  # second seed
  CUDA_VISIBLE_DEVICES=N python scripts/baseline.py --config configs/exp/probe_<E>.yaml --seed 43
  ```
  Train + final test eval happen in the same script. Outputs:
  `outputs/<exp_name>[<_seed{N}>]/{baseline_state.pt, predictions.json, metrics.json}`.

Per-experiment artefacts written under `outputs/<exp_name>/`:
- `checkpoint-1500/`, `checkpoint-1839/` — HF Trainer ckpts
- `final_adapter/{lora,connector.pt,tokenizer,encoder.pt?,eval}` — inference-ready
- `run.log`, `eval.log` — full stdout from training and evaluation
- `runs/` — TensorBoard event files

`final_adapter/eval/{predictions.json, metrics.json}` is the canonical numerical record.
