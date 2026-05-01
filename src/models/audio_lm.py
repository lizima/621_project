"""AudioLM = audio encoder + MLP connector + Qwen2.5 LLM (LoRA).

LLaVA-style splice: every prompt contains exactly one `<|audio|>` token. In
forward, we replace that single embedding with `T_audio` connector outputs,
expanding the sequence by `T_audio - 1`. Labels and attention masks are
expanded the same way; audio-position labels are set to -100 so they don't
contribute to the LM loss.
"""

from __future__ import annotations

import torch
from peft import LoraConfig, get_peft_model
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.connectors.mlp import MLPConnector
from src.data.prompts import AUDIO_TAG
from src.encoders.base import AudioEncoder


class AudioLM(nn.Module):
    """Glue module. Encoder is plain `nn.Module`; LLM is PEFT-wrapped."""

    # HF Trainer 5.x reads this in `_issue_warnings_after_load` when
    # `load_best_model_at_end=True`; PreTrainedModel defines it but our
    # plain nn.Module doesn't, so the lookup raises AttributeError unless
    # we set it explicitly.
    _keys_to_ignore_on_save = None

    def __init__(
        self,
        encoder: AudioEncoder,
        connector: MLPConnector,
        llm_name: str,
        lora_cfg: dict | None = None,
        torch_dtype: torch.dtype = torch.bfloat16,
        attn_implementation: str = "sdpa",
        trust_remote_code: bool = True,
    ):
        super().__init__()
        self.encoder = encoder
        self.connector = connector

        self.tokenizer = AutoTokenizer.from_pretrained(
            llm_name, trust_remote_code=trust_remote_code
        )
        if AUDIO_TAG not in self.tokenizer.get_vocab():
            self.tokenizer.add_special_tokens(
                {"additional_special_tokens": [AUDIO_TAG]}
            )
        self.audio_token_id: int = self.tokenizer.convert_tokens_to_ids(AUDIO_TAG)
        if self.tokenizer.pad_token_id is None:
            # Qwen2.5 ships with eos == "<|im_end|>" but no explicit pad — reuse eos.
            self.tokenizer.pad_token = self.tokenizer.eos_token

        llm = AutoModelForCausalLM.from_pretrained(
            llm_name,
            torch_dtype=torch_dtype,
            attn_implementation=attn_implementation,
            trust_remote_code=trust_remote_code,
        )
        if len(self.tokenizer) != llm.get_input_embeddings().weight.shape[0]:
            llm.resize_token_embeddings(len(self.tokenizer))

        # LoRA must wrap *after* resize, otherwise PEFT freezes the new rows.
        if lora_cfg is not None:
            lc = LoraConfig(task_type="CAUSAL_LM", **lora_cfg)
            llm = get_peft_model(llm, lc)
        self.llm = llm

        llm_hidden = self.llm.get_input_embeddings().weight.shape[1]
        conn_out = self.connector.mlp[-1].out_features
        if conn_out != llm_hidden:
            raise ValueError(
                f"connector out_dim={conn_out} != LLM hidden_size={llm_hidden}; "
                f"set cfg.connector.hidden_dim={llm_hidden}"
            )

    # -------------------- helpers --------------------
    def _input_embed_layer(self) -> nn.Embedding:
        # Works on both raw and PEFT-wrapped models.
        return self.llm.get_input_embeddings()

    def _llm_dtype(self) -> torch.dtype:
        return self._input_embed_layer().weight.dtype

    def _splice_audio(
        self,
        input_ids: torch.Tensor,        # (B, S)
        attention_mask: torch.Tensor,   # (B, S)
        audio_embeds: torch.Tensor,     # (B, T_a, D)
        labels: torch.Tensor | None,    # (B, S) | None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        B, S = input_ids.shape
        T_a = audio_embeds.shape[1]
        device = input_ids.device

        text_embeds = self._input_embed_layer()(input_ids)  # (B, S, D)

        new_embeds, new_attn = [], []
        new_labels = [] if labels is not None else None
        for b in range(B):
            pos = (input_ids[b] == self.audio_token_id).nonzero(as_tuple=False)
            if pos.numel() != 1:
                raise ValueError(
                    f"sample {b}: expected exactly one <|audio|> token in input_ids, got {pos.numel()}"
                )
            i = int(pos[0, 0])
            new_embeds.append(
                torch.cat([text_embeds[b, :i], audio_embeds[b], text_embeds[b, i + 1:]], dim=0)
            )
            audio_attn = torch.ones(T_a, dtype=attention_mask.dtype, device=device)
            new_attn.append(
                torch.cat([attention_mask[b, :i], audio_attn, attention_mask[b, i + 1:]], dim=0)
            )
            if labels is not None:
                audio_lbl = torch.full((T_a,), -100, dtype=labels.dtype, device=device)
                new_labels.append(
                    torch.cat([labels[b, :i], audio_lbl, labels[b, i + 1:]], dim=0)
                )

        new_embeds_t = torch.stack(new_embeds, dim=0)
        new_attn_t = torch.stack(new_attn, dim=0)
        new_labels_t = torch.stack(new_labels, dim=0) if new_labels is not None else None
        return new_embeds_t, new_attn_t, new_labels_t

    # -------------------- forward / generate --------------------
    def _audio_to_embeds(self, audio_waveform: torch.Tensor) -> torch.Tensor:
        encoder_train = any(p.requires_grad for p in self.encoder.parameters())
        if encoder_train:
            audio_features = self.encoder(audio_waveform)
        else:
            with torch.no_grad():
                audio_features = self.encoder(audio_waveform)
        # connector kept in fp32 for numerical stability; cast at the end.
        audio_features = audio_features.to(dtype=next(self.connector.parameters()).dtype)
        audio_embeds = self.connector(audio_features)
        return audio_embeds.to(dtype=self._llm_dtype())

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        audio_waveform: torch.Tensor,
        labels: torch.Tensor | None = None,
    ):
        audio_embeds = self._audio_to_embeds(audio_waveform)
        inputs_embeds, attn, lbl = self._splice_audio(
            input_ids, attention_mask, audio_embeds, labels
        )
        return self.llm(
            inputs_embeds=inputs_embeds,
            attention_mask=attn,
            labels=lbl,
        )

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        audio_waveform: torch.Tensor,
        **gen_kwargs,
    ):
        audio_embeds = self._audio_to_embeds(audio_waveform)
        inputs_embeds, attn, _ = self._splice_audio(
            input_ids, attention_mask, audio_embeds, labels=None
        )
        return self.llm.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=attn,
            **gen_kwargs,
        )

    # -------------------- checkpointing --------------------
    def state_dict(self, *args, **kwargs):
        """Trainable-only state_dict.

        Skips frozen weights (base LLM, and the encoder when it's frozen)
        so HF Trainer intermediate checkpoints stay small and avoid
        PyTorch's safetensors non-contiguous-tensor failure on PANNs'
        STFT conv weight. Always kept:
          * `connector.*`            — fully trainable MLP
          * `llm.*lora_*`            — PEFT LoRA matrices

        Additionally kept when the encoder is trainable (M2 unfrozen):
          * `encoder.*` — `.contiguous()`'d to satisfy safetensors

        Note: this state_dict is NOT round-trippable via `load_state_dict`
        with `strict=True`. Consumers should pass `strict=False`. Our own
        `src/eval/load_model.py` doesn't use it — it loads the connector
        directly from `connector.pt` and the LoRA via `PeftModel.from_pretrained`.
        """
        full = super().state_dict(*args, **kwargs)
        encoder_trainable = any(p.requires_grad for p in self.encoder.parameters())
        kept = {}
        for k, v in full.items():
            if k.startswith("connector."):
                kept[k] = v
            elif k.startswith("llm.") and "lora_" in k:
                kept[k] = v
            elif encoder_trainable and k.startswith("encoder."):
                # safetensors rejects (a) non-contiguous tensors (PANNs STFT)
                # and (b) tensors that share storage (BEATs ties
                # `relative_attention_bias` across all 12 transformer layers).
                # Materialize a private contiguous copy to defuse both.
                kept[k] = v.detach().clone().contiguous()
        return kept

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        """Match the asymmetric `state_dict()` above by defaulting to non-strict."""
        return super().load_state_dict(state_dict, strict=False, assign=assign)

    # -------------------- HF Trainer hooks --------------------
    def gradient_checkpointing_enable(self, **kwargs):
        """Forwarded by HF Trainer when args.gradient_checkpointing=True."""
        self.llm.gradient_checkpointing_enable(**kwargs)
        # PEFT + GC needs the input embeddings to require grad so the
        # checkpointed sub-graph has a leaf with grad to back-prop through.
        if hasattr(self.llm, "enable_input_require_grads"):
            self.llm.enable_input_require_grads()

    def gradient_checkpointing_disable(self):
        self.llm.gradient_checkpointing_disable()

    # -------------------- diagnostics --------------------
    def trainable_param_summary(self) -> dict[str, int]:
        out = {"encoder": 0, "connector": 0, "lora": 0, "llm_base": 0, "embedding": 0}
        for n, p in self.encoder.named_parameters():
            if p.requires_grad:
                out["encoder"] += p.numel()
        for n, p in self.connector.named_parameters():
            if p.requires_grad:
                out["connector"] += p.numel()
        embed_weight = self._input_embed_layer().weight
        for n, p in self.llm.named_parameters():
            if not p.requires_grad:
                continue
            if "lora_" in n.lower():
                out["lora"] += p.numel()
            elif p is embed_weight:
                out["embedding"] += p.numel()
            else:
                out["llm_base"] += p.numel()
        return out
