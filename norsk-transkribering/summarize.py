#!/usr/bin/env python3
"""Oppsummering / plan-generering fra en transkripsjon via sky-API.

MERK: Dette steget sender teksttranskripsjonen til en ekstern tjeneste
(Claude eller OpenAI). Selve lyden forlater aldri maskinen. For svært
sensitive samtaler kan du bytte til en lokal LLM (se README).

Bruk:
    python summarize.py <transkript.md> --type mote
    python summarize.py opptak.transcript.md --type plan
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from config import ROT, last_config

# Nyeste Claude-modell som standard for oppsummering.
STANDARD_CLAUDE_MODELL = "claude-opus-4-8"
STANDARD_OPENAI_MODELL = "gpt-4o"

# type -> promptfil
PROMPT_TYPER = {
    "mote": "motereferat.md",
    "plan": "handlingsplan.md",
    "notat": "notat.md",
}
# type -> utdata-suffiks
UTDATA_SUFFIKS = {
    "mote": "motereferat",
    "plan": "handlingsplan",
    "notat": "notat",
}


def les_prompt(type_: str) -> str:
    filnavn = PROMPT_TYPER.get(type_)
    if not filnavn:
        sys.exit(f"Ukjent type '{type_}'. Gyldige: {', '.join(PROMPT_TYPER)}")
    sti = ROT / "prompts" / filnavn
    if not sti.exists():
        sys.exit(f"Fant ikke promptmal: {sti}")
    return sti.read_text(encoding="utf-8")


def _oppsummer_anthropic(system_prompt: str, transkript: str, cfg: dict) -> str:
    try:
        import anthropic
    except ImportError:
        sys.exit("Mangler 'anthropic'. Kjør: pip install -r requirements.txt")

    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("ANTHROPIC_API_KEY mangler. Se .env.example.")

    modell = cfg["oppsummering"].get("modell") or STANDARD_CLAUDE_MODELL
    client = anthropic.Anthropic()
    resp = client.messages.create(
        model=modell,
        max_tokens=cfg["oppsummering"]["maks_tokens"],
        system=system_prompt,
        messages=[{"role": "user", "content": transkript}],
    )
    return "".join(blokk.text for blokk in resp.content if blokk.type == "text")


def _oppsummer_openai(system_prompt: str, transkript: str, cfg: dict) -> str:
    try:
        from openai import OpenAI
    except ImportError:
        sys.exit("Mangler 'openai'. Avkommenter openai i requirements.txt og installer.")

    if not os.environ.get("OPENAI_API_KEY"):
        sys.exit("OPENAI_API_KEY mangler. Se .env.example.")

    modell = cfg["oppsummering"].get("modell") or STANDARD_OPENAI_MODELL
    client = OpenAI()
    resp = client.chat.completions.create(
        model=modell,
        max_tokens=cfg["oppsummering"]["maks_tokens"],
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": transkript},
        ],
    )
    return resp.choices[0].message.content or ""


def oppsummer(transkript: str, type_: str, cfg: dict) -> str:
    system_prompt = les_prompt(type_)
    backend = cfg["oppsummering"]["backend"]
    if backend == "anthropic":
        return _oppsummer_anthropic(system_prompt, transkript, cfg)
    if backend == "openai":
        return _oppsummer_openai(system_prompt, transkript, cfg)
    sys.exit(f"Ukjent backend '{backend}'. Bruk 'anthropic' eller 'openai'.")


def utdata_sti(transkript_sti: str, type_: str) -> Path:
    """Utled utdatafil, f.eks. opptak.transcript.md -> opptak.motereferat.md"""
    navn = Path(transkript_sti).name
    for suff in (".transcript.md", ".transcript.json", ".md", ".txt"):
        if navn.endswith(suff):
            basis = navn[: -len(suff)]
            break
    else:
        basis = Path(transkript_sti).stem
    mappe = Path(transkript_sti).parent
    return mappe / f"{basis}.{UTDATA_SUFFIKS[type_]}.md"


def main() -> None:
    cfg = last_config(krev_fil=False)

    ap = argparse.ArgumentParser(description="Lag oppsummering/plan fra en transkripsjon.")
    ap.add_argument("transkript", help="Sti til transkripsjon (.md eller .txt)")
    ap.add_argument("--type", required=True, choices=list(PROMPT_TYPER),
                    help="mote = møtereferat, plan = handlingsplan, notat = oppsummering")
    args = ap.parse_args()

    if not Path(args.transkript).exists():
        sys.exit(f"Fant ikke transkripsjonen: {args.transkript}")

    transkript = Path(args.transkript).read_text(encoding="utf-8")
    print(f"Oppsummerer ({args.type}) via {cfg['oppsummering']['backend']} ...")
    resultat = oppsummer(transkript, args.type, cfg)

    ut = utdata_sti(args.transkript, args.type)
    ut.write_text(resultat, encoding="utf-8")
    print(f"✓ Skrev {ut}")


if __name__ == "__main__":
    main()
