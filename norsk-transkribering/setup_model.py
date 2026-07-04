#!/usr/bin/env python3
"""Engangsoppsett: last ned NB-Whisper og konverter til CTranslate2-format.

faster-whisper/WhisperX bruker CTranslate2 og trenger modellen i CT2-format.
Dette skriptet laster ned NB-Whisper fra Hugging Face og konverterer den.
Kjøres én gang (eller når du bytter modell i config.yaml).

Bruk:
    python setup_model.py                    # bruker config.yaml
    python setup_model.py --model NbAiLab/nb-whisper-large
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from config import last_config


def default_ct2_mappe(hf_modell: str) -> str:
    """Utled en fornuftig utdatamappe fra modellnavnet."""
    navn = hf_modell.rstrip("/").split("/")[-1]
    return f"models/{navn}-ct2"


def konverter(hf_modell: str, ct2_mappe: str, quantization: str = "int8") -> None:
    mappe = Path(ct2_mappe)
    if mappe.exists() and any(mappe.iterdir()):
        print(f"✓ Modellen finnes allerede i {ct2_mappe} – hopper over konvertering.")
        return

    mappe.parent.mkdir(parents=True, exist_ok=True)
    print(f"Konverterer {hf_modell} → {ct2_mappe} (quantization={quantization}) ...")
    print("Første gang lastes modellen ned fra Hugging Face. Dette kan ta litt tid.")

    cmd = [
        "ct2-transformers-converter",
        "--model", hf_modell,
        "--output_dir", ct2_mappe,
        "--copy_files", "tokenizer.json", "preprocessor_config.json",
        "--quantization", quantization,
    ]
    try:
        subprocess.run(cmd, check=True)
    except FileNotFoundError:
        sys.exit(
            "Fant ikke 'ct2-transformers-converter'. Installer avhengighetene først:\n"
            "    pip install -r requirements.txt"
        )
    except subprocess.CalledProcessError as e:
        sys.exit(f"Konvertering feilet (kode {e.returncode}). Se feilmeldingen over.")

    print(f"✓ Ferdig. CT2-modell ligger i {ct2_mappe}")


def main() -> None:
    cfg = last_config(krev_fil=False)
    tr = cfg.get("transkribering", {})

    ap = argparse.ArgumentParser(description="Konverter NB-Whisper til CTranslate2.")
    ap.add_argument("--model", default=tr.get("hf_modell", "NbAiLab/nb-whisper-medium"),
                    help="Hugging Face-modell (f.eks. NbAiLab/nb-whisper-large)")
    ap.add_argument("--out", default=None, help="Utdatamappe for CT2-modellen")
    ap.add_argument("--quantization", default="int8",
                    choices=["int8", "int8_float16", "float16", "float32"],
                    help="Kvantisering (int8 er raskest/minst på CPU)")
    args = ap.parse_args()

    ct2_mappe = args.out or tr.get("ct2_mappe") or default_ct2_mappe(args.model)

    konverter(args.model, ct2_mappe, args.quantization)

    print()
    print("Neste steg:")
    print("  1. Sørg for at config.yaml peker på riktig ct2_mappe:")
    print(f"       ct2_mappe: {ct2_mappe}")
    print("  2. Kjør en transkribering:")
    print("       python run.py <lydfil> --type notat")


if __name__ == "__main__":
    main()
