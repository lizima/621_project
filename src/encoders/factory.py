"""Audio encoder factory: build_encoder(cfg) -> AudioEncoder."""

from __future__ import annotations

from pathlib import Path

from .base import AudioEncoder

_BUILDERS: dict[str, callable] = {}


def _register(name: str):
    def deco(fn):
        _BUILDERS[name] = fn
        return fn
    return deco


@_register("panns")
def _build_panns(cfg, project_root: Path) -> AudioEncoder:
    from .panns import PANNsEncoder
    return PANNsEncoder(ckpt_path=project_root / cfg.encoder.ckpt)


@_register("beats")
def _build_beats(cfg, project_root: Path) -> AudioEncoder:
    from .beats import BEATsEncoder
    return BEATsEncoder(ckpt_path=project_root / cfg.encoder.ckpt)


@_register("clap")
def _build_clap(cfg, project_root: Path) -> AudioEncoder:
    from .clap import CLAPEncoder
    amodel = cfg.encoder.get("amodel", "HTSAT-tiny")
    return CLAPEncoder(ckpt_path=project_root / cfg.encoder.ckpt, amodel=amodel)


def build_encoder(cfg, project_root: str | Path = ".") -> AudioEncoder:
    name = cfg.encoder.name
    if name not in _BUILDERS:
        raise ValueError(
            f"Unknown encoder.name={name!r}; expected one of {sorted(_BUILDERS)}"
        )
    encoder = _BUILDERS[name](cfg, Path(project_root))
    if cfg.encoder.get("freeze", True):
        encoder.freeze()
    return encoder
