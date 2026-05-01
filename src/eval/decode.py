"""Batched `model.generate(...)` over a record list, then parse into
predicted instrument lists.
"""

from __future__ import annotations

from typing import Callable

import torch
from tqdm import tqdm

from src.data.prompts import build_instruction, parse_response


@torch.no_grad()
def generate_predictions(
    model,                      # AudioLM (with PEFT) on the right device, .eval()
    records: list[dict],
    class_list: list[str],
    audio_loader: Callable[[str], torch.Tensor],
    device: str,
    batch_size: int = 4,
    max_new_tokens: int = 64,
) -> list[dict]:
    """For each record, run generate and parse predicted instruments.

    The instruction is identical for every sample, so we tokenize it once
    and replicate across the batch.
    """
    instruction = build_instruction(class_list)
    msgs = [{"role": "user", "content": instruction}]
    user_prompt = model.tokenizer.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True
    )
    enc = model.tokenizer(
        user_prompt, return_tensors="pt", add_special_tokens=False
    )
    base_iid = enc.input_ids[0]
    base_attn = enc.attention_mask[0]

    pad_id = model.tokenizer.pad_token_id
    eos_id = model.tokenizer.eos_token_id

    predictions: list[dict] = []
    for i in tqdm(range(0, len(records), batch_size), desc="generate"):
        batch = records[i : i + batch_size]
        b = len(batch)
        input_ids = base_iid.unsqueeze(0).repeat(b, 1).to(device)
        attention_mask = base_attn.unsqueeze(0).repeat(b, 1).to(device)
        audios = torch.stack([audio_loader(rec["audio_path"]) for rec in batch], dim=0).to(device)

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
        # When forwarded with `inputs_embeds`, transformers' generate returns
        # only the newly generated token IDs (no prompt prefix).
        decoded = model.tokenizer.batch_decode(gen, skip_special_tokens=True)
        for rec, txt in zip(batch, decoded):
            preds = parse_response(txt, class_list)
            predictions.append(
                {
                    "sample_key": rec["sample_key"],
                    "raw_text": txt,
                    "pred_instruments": preds,
                    "annotated_instruments": rec["annotated_instruments"],
                    "positive_instruments": rec["positive_instruments"],
                }
            )
    return predictions
