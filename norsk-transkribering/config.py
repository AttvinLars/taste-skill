"""Felles konfig-lasting for skriptene.

Leser config.yaml (eller config.example.yaml som fallback) og laster .env.
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:  # python-dotenv er valgfri; miljøvariabler kan settes manuelt
    pass

ROT = Path(__file__).resolve().parent

# Standardverdier så skriptene fungerer selv uten fullstendig config.
STANDARD: dict[str, Any] = {
    "transkribering": {
        "hf_modell": "NbAiLab/nb-whisper-medium",
        "ct2_mappe": "models/nb-whisper-medium-ct2",
        "sprak": "no",
        "device": "cpu",
        "compute_type": "int8",
        "batch_size": 8,
        "align_modell": None,
    },
    "diarisering": {
        "aktiver": True,
        "min_talere": None,
        "max_talere": None,
    },
    "oppsummering": {
        "backend": "anthropic",
        "maks_tokens": 4000,
    },
}


def _flett(grunn: dict, over: dict) -> dict:
    """Rekursiv fletting: verdier i `over` overstyrer `grunn`."""
    ut = copy.deepcopy(grunn)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(ut.get(k), dict):
            ut[k] = _flett(ut[k], v)
        else:
            ut[k] = v
    return ut


def last_config(sti: str | None = None, krev_fil: bool = True) -> dict[str, Any]:
    """Last konfig og flett over standardverdiene.

    Leter etter config.yaml, deretter config.example.yaml, hvis `sti` ikke er gitt.
    """
    if sti:
        fil = Path(sti)
    else:
        fil = ROT / "config.yaml"
        if not fil.exists():
            fil = ROT / "config.example.yaml"

    if not fil.exists():
        if krev_fil:
            raise FileNotFoundError(
                "Fant ingen config.yaml. Kopier config.example.yaml til config.yaml."
            )
        return copy.deepcopy(STANDARD)

    with open(fil, "r", encoding="utf-8") as f:
        bruker = yaml.safe_load(f) or {}

    return _flett(STANDARD, bruker)
