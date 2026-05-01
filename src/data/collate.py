"""Collator: tokenize chat-templated prompt+response, mask user span in
labels, stack waveforms.

Outputs match `AudioLM.forward(input_ids, attention_mask, audio_waveform, labels)`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch


@dataclass
class AudioLMCollator:
    tokenizer: Any
    audio_token_id: int
    max_seq_length: int
    label_pad_id: int = -100

    def _tokenize_one(self, instruction: str, response: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (input_ids, attention_mask, labels) with user span masked."""
        msgs = [
            {"role": "user", "content": instruction},
            {"role": "assistant", "content": response},
        ]
        full_text = self.tokenizer.apply_chat_template(msgs, tokenize=False)
        # `add_generation_prompt=True` reproduces the exact prefix that the
        # full-text rendering uses up to the start of the assistant turn.
        user_prefix = self.tokenizer.apply_chat_template(
            msgs[:1], tokenize=False, add_generation_prompt=True
        )

        full = self.tokenizer(
            full_text,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_seq_length,
            add_special_tokens=False,
        )
        user_ids = self.tokenizer(
            user_prefix,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_seq_length,
            add_special_tokens=False,
        ).input_ids
        user_len = int(user_ids.shape[1])

        input_ids = full.input_ids[0]
        attention_mask = full.attention_mask[0]
        labels = input_ids.clone()
        labels[: min(user_len, labels.shape[0])] = self.label_pad_id

        if (input_ids == self.audio_token_id).sum().item() != 1:
            raise RuntimeError(
                f"expected exactly one <|audio|> token after tokenization; "
                f"got {(input_ids == self.audio_token_id).sum().item()}"
            )
        return input_ids, attention_mask, labels

    def __call__(self, batch: list[dict]) -> dict:
        ids_list, attn_list, lbl_list = [], [], []
        wave_list = []
        for rec in batch:
            iid, attn, lbl = self._tokenize_one(rec["instruction"], rec["response"])
            ids_list.append(iid)
            attn_list.append(attn)
            lbl_list.append(lbl)
            wave_list.append(rec["audio_waveform"])

        max_len = max(int(x.shape[0]) for x in ids_list)
        pad_id = int(self.tokenizer.pad_token_id)
        for i, (iid, attn, lbl) in enumerate(zip(ids_list, attn_list, lbl_list)):
            pad = max_len - int(iid.shape[0])
            if pad > 0:
                ids_list[i] = torch.cat(
                    [iid, torch.full((pad,), pad_id, dtype=iid.dtype)], dim=0
                )
                attn_list[i] = torch.cat(
                    [attn, torch.zeros(pad, dtype=attn.dtype)], dim=0
                )
                lbl_list[i] = torch.cat(
                    [lbl, torch.full((pad,), self.label_pad_id, dtype=lbl.dtype)],
                    dim=0,
                )

        return {
            "input_ids": torch.stack(ids_list, dim=0),
            "attention_mask": torch.stack(attn_list, dim=0),
            "labels": torch.stack(lbl_list, dim=0),
            "audio_waveform": torch.stack(wave_list, dim=0),
        }
