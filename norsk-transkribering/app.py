#!/usr/bin/env python3
"""Enkelt grafisk grensesnitt for norsk dialekt-transkribering.

Kjør:
    python app.py

Åpner en lokal nettside (http://127.0.0.1:7860) med to faner:
  🎙️  Live (nær sanntid) – tekst kommer fortløpende mens du snakker
  📁  Fil eller opptak    – transkriber en ferdig fil eller et opptak

Under begge: lag møtereferat / handlingsplan / notat, og last ned resultatet.

Merk: lyden transkriberes lokalt. Kun teksten sendes til sky-API-et når du
trykker «Lag oppsummering». Diarisering (hvem sa hva) kan ikke gjøres live –
talerskille kjøres på hele opptaket når du stopper live-opptaket, eller i
fil-fanen.
"""
from __future__ import annotations

import datetime as _dt
from pathlib import Path

import gradio as gr

from config import last_config
from summarize import UTDATA_SUFFIKS, oppsummer
from transcribe import (
    last_modell,
    til_markdown,
    transkriber,
    transkriber_array,
    _normaliser_audio,
)

CFG = last_config(krev_fil=False)
UTMAPPE = Path(__file__).resolve().parent / "gui-utdata"
UTMAPPE.mkdir(exist_ok=True)

# Oppsummeringstype: etikett i UI -> intern nøkkel i summarize.py
TYPE_VALG = {
    "Møtereferat": "mote",
    "Handlingsplan": "plan",
    "Notat / oppsummering": "notat",
}

# Modellen lastes én gang og gjenbrukes (både live og full transkribering).
_MODELL = None


def hent_modell():
    global _MODELL
    if _MODELL is None:
        _MODELL = last_modell(CFG)
    return _MODELL


def _tidsstempel() -> str:
    return _dt.datetime.now().strftime("%Y%m%d-%H%M%S")


# --------------------------------------------------------------------------- #
# Live-fane (nær sanntid)
# --------------------------------------------------------------------------- #
def live_transkriber(chunk, lyd_state, tekst_state):
    """Kalles hvert par sekunder med en ny lyd-chunk fra mikrofonen.

    Vi akkumulerer all lyden og transkriberer hele opptaket på nytt hver gang –
    det gir sammenhengende tekst (samme mønster som Gradios ASR-eksempel)."""
    import numpy as np

    if chunk is None:
        return lyd_state, tekst_state, tekst_state or ""

    sr, y = chunk
    y = _normaliser_audio(y, sr)
    lyd_state = y if lyd_state is None else np.concatenate([lyd_state, y])

    try:
        result = hent_modell().transcribe(lyd_state, batch_size=CFG["transkribering"]["batch_size"])
        tekst = " ".join((seg.get("text") or "").strip() for seg in result.get("segments", []))
    except Exception as e:
        tekst = tekst_state or ""
        print(f"Live-transkribering feilet på en chunk: {e}")

    return lyd_state, tekst, tekst


def fullfor_live(lyd_state):
    """Når live-opptaket stoppes: kjør full transkribering + diarisering."""
    import numpy as np

    if lyd_state is None or not len(lyd_state):
        return "*Ingen lyd tatt opp.*", "", None, *_ingen_nedlasting()

    result = transkriber_array(np.asarray(lyd_state), CFG, model=hent_modell())
    md = til_markdown(result, "live-opptak")
    tr_md, tr_json = _skriv_transkript(result, md, "live-opptak")
    return md, md, result, gr.File(value=tr_md, visible=True), gr.File(value=tr_json, visible=True)


# --------------------------------------------------------------------------- #
# Fil-/opptaksfane
# --------------------------------------------------------------------------- #
def transkriber_fil(lydfil, diariser):
    if not lydfil:
        return "*Velg en fil eller ta opp lyd først.*", "", None, *_ingen_nedlasting()

    result = transkriber(lydfil, CFG, diariser=diariser, model=hent_modell())
    md = til_markdown(result, lydfil)
    tr_md, tr_json = _skriv_transkript(result, md, Path(lydfil).stem)
    return md, md, result, gr.File(value=tr_md, visible=True), gr.File(value=tr_json, visible=True)


# --------------------------------------------------------------------------- #
# Delt: oppsummering + nedlasting
# --------------------------------------------------------------------------- #
def lag_oppsummering(transkript, type_etikett):
    if not transkript or not transkript.strip() or transkript.startswith("*"):
        return "*Transkriber noe først.*", gr.File(visible=False)

    type_ = TYPE_VALG.get(type_etikett, "notat")
    try:
        tekst = oppsummer(transkript, type_, CFG)
    except SystemExit as e:
        return f"*Feil: {e}*", gr.File(visible=False)

    fil = UTMAPPE / f"{_tidsstempel()}.{UTDATA_SUFFIKS[type_]}.md"
    fil.write_text(tekst, encoding="utf-8")
    return tekst, gr.File(value=str(fil), visible=True)


def _ingen_nedlasting():
    return gr.File(visible=False), gr.File(visible=False)


def _skriv_transkript(result, md: str, basis: str) -> tuple[str, str]:
    import json

    stamp = _tidsstempel()
    md_sti = UTMAPPE / f"{stamp}-{basis}.transcript.md"
    json_sti = UTMAPPE / f"{stamp}-{basis}.transcript.json"
    md_sti.write_text(md, encoding="utf-8")
    json_sti.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return str(md_sti), str(json_sti)


# --------------------------------------------------------------------------- #
# Grensesnitt
# --------------------------------------------------------------------------- #
def bygg_ui() -> gr.Blocks:
    with gr.Blocks(title="Norsk dialekt-transkribering") as demo:
        gr.Markdown(
            "# 🎧 Norsk dialekt-transkribering\n"
            "Ta opp eller last opp lyd, få transkripsjon, og lag "
            "møtereferat, handlingsplan eller oppsummering.\n\n"
            "*Lyden behandles lokalt. Kun teksten sendes ut når du lager oppsummering.*"
        )

        # Delt tilstand + visning
        result_state = gr.State(None)
        transkript_state = gr.State("")

        with gr.Tabs():
            with gr.TabItem("🎙️ Live (nær sanntid)"):
                gr.Markdown(
                    "Snakk – teksten kommer fortløpende (noen sekunder på "
                    "etterskudd). Når du **stopper**, lages en full transkripsjon "
                    "med talerskille nede."
                )
                mic = gr.Audio(sources=["microphone"], streaming=True, type="numpy",
                               label="Mikrofon")
                live_tekst = gr.Textbox(label="Løpende tekst", lines=8, interactive=False)
                lyd_state = gr.State(None)
                tekst_state = gr.State("")

                mic.stream(
                    live_transkriber,
                    inputs=[mic, lyd_state, tekst_state],
                    outputs=[lyd_state, tekst_state, live_tekst],
                    stream_every=5,
                )

            with gr.TabItem("📁 Fil eller opptak"):
                fil_inn = gr.Audio(sources=["upload", "microphone"], type="filepath",
                                   label="Lydfil eller opptak")
                diar_chk = gr.Checkbox(
                    value=CFG["diarisering"]["aktiver"],
                    label="Skill mellom talere (diarisering)",
                )
                fil_btn = gr.Button("Transkriber", variant="primary")

        gr.Markdown("## Transkripsjon")
        transkript_md = gr.Markdown()
        with gr.Row():
            last_ned_md = gr.File(label="Last ned transkripsjon (.md)", visible=False)
            last_ned_json = gr.File(label="Last ned rådata (.json)", visible=False)

        gr.Markdown("## Oppsummering / plan")
        with gr.Row():
            type_valg = gr.Radio(
                choices=list(TYPE_VALG), value="Notat / oppsummering",
                label="Hva vil du lage?",
            )
            summ_btn = gr.Button("Lag oppsummering", variant="primary")
        oppsummering_md = gr.Markdown()
        last_ned_oppsum = gr.File(label="Last ned resultat (.md)", visible=False)

        # Koblinger
        mic.stop_recording(
            fullfor_live,
            inputs=[lyd_state],
            outputs=[transkript_md, transkript_state, result_state, last_ned_md, last_ned_json],
        )
        fil_btn.click(
            transkriber_fil,
            inputs=[fil_inn, diar_chk],
            outputs=[transkript_md, transkript_state, result_state, last_ned_md, last_ned_json],
        )
        summ_btn.click(
            lag_oppsummering,
            inputs=[transkript_state, type_valg],
            outputs=[oppsummering_md, last_ned_oppsum],
        )

    return demo


if __name__ == "__main__":
    bygg_ui().launch(inbrowser=True)
