#!/usr/bin/env python3
"""Transkribering + diarisering av lyd med NB-Whisper via WhisperX.

Lyd forblir 100 % lokalt – ingenting sendes ut i dette steget.

Bruk:
    python transcribe.py <lydfil>
    python transcribe.py <lydfil> --no-diarize --model NbAiLab/nb-whisper-large
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from config import last_config


def _fmt_tid(sekunder: float | None) -> str:
    """Formatér sekunder som [MM:SS]."""
    if sekunder is None:
        return "[--:--]"
    total = int(sekunder)
    return f"[{total // 60:02d}:{total % 60:02d}]"


def _last_diarization_pipeline(hf_token: str, device: str):
    """Hent DiarizationPipeline uansett WhisperX-versjon (API-en har flyttet seg)."""
    try:
        from whisperx.diarize import DiarizationPipeline  # nyere versjoner
    except ImportError:
        from whisperx import DiarizationPipeline  # eldre versjoner
    return DiarizationPipeline(use_auth_token=hf_token, device=device)


def last_modell(cfg: dict[str, Any]):
    """Last WhisperX-modellen fra den CT2-konverterte NB-Whisper-mappen.

    Egen funksjon så GUI-et kan laste modellen én gang og gjenbruke den.
    """
    import whisperx

    tr = cfg["transkribering"]
    ct2_mappe = tr["ct2_mappe"]
    if not Path(ct2_mappe).exists():
        sys.exit(
            f"Fant ikke den konverterte modellen i '{ct2_mappe}'.\n"
            f"Kjør først: python setup_model.py"
        )
    print(f"Laster modell fra {ct2_mappe} "
          f"(device={tr['device']}, compute_type={tr['compute_type']}) ...")
    return whisperx.load_model(
        ct2_mappe, tr["device"], compute_type=tr["compute_type"], language=tr["sprak"]
    )


def _normaliser_audio(y, sr: int):
    """Gjør et lyd-array om til float32 mono 16 kHz (formatet WhisperX vil ha).

    Brukes for live-chunks fra mikrofonen (Gradio gir (sr, np.ndarray))."""
    import numpy as np

    y = np.asarray(y)
    if y.ndim > 1:                      # stereo -> mono
        y = y.mean(axis=1)
    y = y.astype(np.float32)
    if y.size and np.abs(y).max() > 1.0:
        y = y / 32768.0                 # int16-verdier (Gradio-mic) -> [-1, 1]
    if sr != 16000 and y.size:
        import torch
        import torchaudio.functional as AF
        y = AF.resample(torch.from_numpy(y), sr, 16000).numpy()
    return y.astype(np.float32)


def transkriber_array(audio, cfg: dict[str, Any], model=None,
                      diariser: bool | None = None) -> dict[str, Any]:
    """Transkriber (+ valgfri align/diarisering) et lyd-array i minnet.

    `audio` må være float32 mono 16 kHz (bruk `_normaliser_audio` ved behov).
    Delt kodesti for både CLI (`transkriber`) og GUI-et.
    """
    import whisperx

    tr = cfg["transkribering"]
    dia = cfg["diarisering"]
    device = tr["device"]
    sprak = tr["sprak"]

    if diariser is None:
        diariser = dia["aktiver"]
    if model is None:
        model = last_modell(cfg)

    print("Transkriberer ...")
    result = model.transcribe(audio, batch_size=tr["batch_size"])
    result.setdefault("language", sprak)

    # Ordjustering (valgfri): gir presise tidsstempler per ord.
    align_modell = tr.get("align_modell")
    if align_modell is not None:
        try:
            print(f"Justerer ord (align_modell={align_modell}) ...")
            model_a, metadata = whisperx.load_align_model(
                language_code=result["language"], device=device, model_name=align_modell
            )
            result = whisperx.align(
                result["segments"], model_a, metadata, audio, device,
                return_char_alignments=False,
            )
            result.setdefault("language", sprak)
        except Exception as e:  # justering er ikke kritisk – fortsett uten
            print(f"  Advarsel: ordjustering hoppet over ({e}).")

    # Diarisering (hvem sa hva)
    if diariser:
        hf_token = os.environ.get("HF_TOKEN")
        if not hf_token:
            print("  Advarsel: HF_TOKEN mangler – hopper over diarisering. "
                  "Se .env.example.")
        else:
            print("Diariserer (skiller talere) ...")
            try:
                diarize_model = _last_diarization_pipeline(hf_token, device)
                kwargs: dict[str, Any] = {}
                if dia.get("min_talere") is not None:
                    kwargs["min_speakers"] = dia["min_talere"]
                if dia.get("max_talere") is not None:
                    kwargs["max_speakers"] = dia["max_talere"]
                diarize_segments = diarize_model(audio, **kwargs)
                result = whisperx.assign_word_speakers(diarize_segments, result)
            except Exception as e:
                print(f"  Advarsel: diarisering feilet ({e}). Fortsetter uten talermerking.")

    return result


def transkriber(lydfil: str, cfg: dict[str, Any], diariser: bool | None = None,
                hf_modell: str | None = None, model=None) -> dict[str, Any]:
    """Transkriber (og diariser) en lydfil. Returnerer WhisperX-resultatet."""
    import whisperx

    if not Path(lydfil).exists():
        sys.exit(f"Fant ikke lydfilen: {lydfil}")

    print(f"Leser lyd: {lydfil}")
    audio = whisperx.load_audio(lydfil)
    return transkriber_array(audio, cfg, model=model, diariser=diariser)


def til_markdown(result: dict[str, Any], kilde: str) -> str:
    """Bygg en lesbar Markdown-transkripsjon med tidsstempler og talermerking."""
    linjer = [f"# Transkripsjon: {Path(kilde).name}", ""]
    forrige_taler = None
    for seg in result.get("segments", []):
        tekst = (seg.get("text") or "").strip()
        if not tekst:
            continue
        taler = seg.get("speaker")  # f.eks. "SPEAKER_00" hvis diarisert
        tid = _fmt_tid(seg.get("start"))
        if taler and taler != forrige_taler:
            linjer.append("")
            linjer.append(f"**{taler}**")
            forrige_taler = taler
        linjer.append(f"{tid} {tekst}")
    return "\n".join(linjer).strip() + "\n"


def skriv_utdata(result: dict[str, Any], lydfil: str) -> tuple[Path, Path]:
    """Skriv .transcript.json (rådata) og .transcript.md (lesbar). Returnerer stiene."""
    basis = Path(lydfil).with_suffix("")
    json_sti = Path(f"{basis}.transcript.json")
    md_sti = Path(f"{basis}.transcript.md")

    with open(json_sti, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    with open(md_sti, "w", encoding="utf-8") as f:
        f.write(til_markdown(result, lydfil))

    return json_sti, md_sti


def main() -> None:
    cfg = last_config(krev_fil=False)
    tr = cfg["transkribering"]

    ap = argparse.ArgumentParser(description="Transkriber og diariser lyd med NB-Whisper.")
    ap.add_argument("lydfil", help="Sti til lydfil (m4a, mp3, wav, ...)")
    ap.add_argument("--model", default=None, help="Overstyr HF-modell (info; bruk setup_model.py for konvertering)")
    dia_grp = ap.add_mutually_exclusive_group()
    dia_grp.add_argument("--diarize", dest="diarize", action="store_true", help="Slå på diarisering")
    dia_grp.add_argument("--no-diarize", dest="diarize", action="store_false", help="Slå av diarisering")
    ap.set_defaults(diarize=None)
    args = ap.parse_args()

    result = transkriber(args.lydfil, cfg, diariser=args.diarize, hf_modell=args.model or tr.get("hf_modell"))
    json_sti, md_sti = skriv_utdata(result, args.lydfil)
    print(f"✓ Skrev {json_sti}")
    print(f"✓ Skrev {md_sti}")


if __name__ == "__main__":
    main()
