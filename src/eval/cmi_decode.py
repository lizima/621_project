"""Generate predictions on CMI-Bench records.

We reuse the CMI-Bench instruction verbatim (per-task), append a single
``<|audio|>`` placeholder so the model knows where the audio embedding
splices in, and run greedy generation. Within one task the instruction
text is identical for every sample, so we tokenize it once and replicate
across the batch (same trick as the OpenMIC decoder).

Returned predictions carry both the parsed labels and the raw text, which
keeps the artifacts useful for later inspection (e.g. checking whether a
wrong answer was a near-miss spelling).
"""

from __future__ import annotations

from typing import Callable

import torch
from tqdm import tqdm

from src.data.cmi_dataset import CMIRecord
from src.eval.cmi_metrics import normalise, predict_labels_substring

AUDIO_TAG = "<|audio|>"


def build_cmi_prompt(instruction: str) -> str:
    """Append our model's audio placeholder to the CMI instruction.

    The CMI jsonl uses ``<|SOA|><AUDIO><|EOA|>`` as a placeholder in its
    ``input`` field. Our AudioLM expects exactly one ``<|audio|>`` token
    in the prompt — we append a short ``Audio: <|audio|>`` line, mirroring
    the OpenMIC training prompt format.
    """
    return f"{instruction.rstrip()}\n\nAudio: {AUDIO_TAG}"


def _parse_for_task(text: str, task: str, class_list: list[str]) -> list[str]:
    if task == "nsynth":
        # Substring + mutual-exclusion: pick at most one class.
        resp = normalise(text)
        norm = [(c, normalise(c)) for c in class_list]
        hits = [orig for orig, n in norm if n and n in resp]
        if len(hits) == 1:
            return hits
        return []  # ambiguous / missing — counts as wrong in accuracy
    if task == "mtg":
        return predict_labels_substring(text, class_list)
    raise ValueError(f"unknown task {task!r}")


@torch.no_grad()
def generate_cmi_predictions(
    model,                                     # AudioLM (with PEFT) on device, .eval()
    records: list[CMIRecord],
    class_list: list[str],
    audio_loader: Callable[[str], torch.Tensor],
    device: str,
    batch_size: int = 4,
    max_new_tokens: int = 64,
) -> list[dict]:
    if not records:
        return []
    task = records[0].task
    # Within a CMI task the instruction is the same for every row → tokenize once.
    instruction = records[0].instruction
    prompt_text = build_cmi_prompt(instruction)
    msgs = [{"role": "user", "content": prompt_text}]
    user_prompt = model.tokenizer.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True
    )
    enc = model.tokenizer(user_prompt, return_tensors="pt", add_special_tokens=False)
    base_iid = enc.input_ids[0]
    base_attn = enc.attention_mask[0]

    pad_id = model.tokenizer.pad_token_id
    eos_id = model.tokenizer.eos_token_id

    predictions: list[dict] = []
    for i in tqdm(range(0, len(records), batch_size), desc=f"cmi-{task} generate"):
        batch = records[i : i + batch_size]
        b = len(batch)
        input_ids = base_iid.unsqueeze(0).repeat(b, 1).to(device)
        attention_mask = base_attn.unsqueeze(0).repeat(b, 1).to(device)
        audios = torch.stack(
            [audio_loader(rec.audio_path) for rec in batch], dim=0
        ).to(device)

        gen = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            audio_waveform=audios,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            num_beams=1,
            pad_token_id=pad_id,
            eos_token_id=eos_id,
        )
        decoded = model.tokenizer.batch_decode(gen, skip_special_tokens=True)
        for rec, txt in zip(batch, decoded):
            preds = _parse_for_task(txt, task, class_list)
            predictions.append({
                "sample_key": rec.sample_key,
                "task": task,
                "response": txt,
                "pred_labels": preds,
                "gold_labels": rec.gold_labels,
                "gold_text": rec.gold_text,
            })
    return predictions
