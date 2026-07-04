#!/usr/bin/env python3
"""Orkestrator: lydfil → transkripsjon (+ diarisering) → oppsummering/plan.

Kjører hele løypa i ett steg. Enkeltstegene finnes også i transcribe.py og
summarize.py hvis du vil kjøre dem hver for seg.

Bruk:
    python run.py opptak.m4a --type mote
    python run.py notat.m4a --type notat --no-diarize
    python run.py samtale.m4a --type plan
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from config import last_config
from summarize import PROMPT_TYPER, oppsummer, utdata_sti
from transcribe import skriv_utdata, til_markdown, transkriber


def main() -> None:
    cfg = last_config(krev_fil=False)

    ap = argparse.ArgumentParser(
        description="Transkriber norsk (dialekt) lyd og lag oppsummering/plan."
    )
    ap.add_argument("lydfil", help="Sti til lydfil (m4a, mp3, wav, ...)")
    ap.add_argument("--type", required=True, choices=list(PROMPT_TYPER),
                    help="mote = møtereferat, plan = handlingsplan, notat = oppsummering")
    ap.add_argument("--model", default=None, help="Overstyr HF-modellnavn (info)")
    dia_grp = ap.add_mutually_exclusive_group()
    dia_grp.add_argument("--diarize", dest="diarize", action="store_true")
    dia_grp.add_argument("--no-diarize", dest="diarize", action="store_false")
    ap.set_defaults(diarize=None)
    ap.add_argument("--kun-transkriber", action="store_true",
                    help="Stopp etter transkripsjon (ingen sky-API brukes)")
    args = ap.parse_args()

    if not Path(args.lydfil).exists():
        sys.exit(f"Fant ikke lydfilen: {args.lydfil}")

    # 1) Transkribering + diarisering (lokalt)
    result = transkriber(args.lydfil, cfg, diariser=args.diarize,
                         hf_modell=args.model or cfg["transkribering"].get("hf_modell"))
    json_sti, md_sti = skriv_utdata(result, args.lydfil)
    print(f"✓ Transkripsjon: {md_sti}")

    if args.kun_transkriber:
        return

    # 2) Oppsummering / plan (sky-API – kun tekst sendes ut)
    transkript_tekst = til_markdown(result, args.lydfil)
    print(f"Oppsummerer ({args.type}) via {cfg['oppsummering']['backend']} ...")
    resultat = oppsummer(transkript_tekst, args.type, cfg)

    ut = utdata_sti(str(md_sti), args.type)
    ut.write_text(resultat, encoding="utf-8")
    print(f"✓ {args.type}: {ut}")


if __name__ == "__main__":
    main()
