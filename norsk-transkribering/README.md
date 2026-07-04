# Norsk dialekt-transkribering

Transkriber egne notater, møter og telefonsamtaler til tekst, og generer
**oppsummeringer** og **handlingsplaner** automatisk.

Bygget rundt **[NB-Whisper](https://huggingface.co/NbAiLab/nb-whisper-large)**
fra Nasjonalbiblioteket – en Whisper-modell trent på 66 000 timer norsk tale,
inkludert **dialekter**. Den er klart bedre på norsk dialekt enn vanlig
`openai/whisper`.

- 🎙️ **Transkribering** med NB-Whisper (via [WhisperX](https://github.com/m-bain/whisperX) + faster-whisper)
- 🗣️ **Diarisering** – skiller hvem som sier hva (pyannote)
- 📝 **Oppsummering / plan** via Claude eller OpenAI
- 🖥️ **Enkelt grensesnitt** i nettleseren med live nær-sanntids-transkribering (`python app.py`)
- 🔒 **Lyden forblir lokalt** – kun den ferdige teksten sendes til sky-API-et

## Personvern

| Steg | Hvor kjøres det | Data ut |
| --- | --- | --- |
| Transkribering + diarisering | 100 % lokalt på maskinen din | Ingenting |
| Oppsummering / plan | Sky-API (Claude/OpenAI) | Kun **teksttranskripsjonen** |

Lydopptakene dine forlater altså aldri maskinen. For svært sensitive samtaler
kan du bytte til en lokal LLM – se [Bytte til lokal LLM](#bytte-til-lokal-llm).

## Installasjon (macOS / Apple Silicon)

```bash
# 1. Systemavhengighet (lyd-dekoding)
brew install ffmpeg

# 2. Python-miljø
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 3. Nøkler
cp .env.example .env      # fyll inn HF_TOKEN og ANTHROPIC_API_KEY
cp config.example.yaml config.yaml
```

**Hugging Face-token (kreves for diarisering):**
1. Lag en gratis token: https://huggingface.co/settings/tokens
2. Godta vilkårene på begge modellsidene (ellers feiler nedlastingen):
   - https://huggingface.co/pyannote/speaker-diarization-3.1
   - https://huggingface.co/pyannote/segmentation-3.0
3. Lim tokenen inn i `.env` som `HF_TOKEN=...`

> **Merk om Apple Silicon:** CTranslate2 kjører på CPU (ikke Metal/GPU), men
> bruker Apples Accelerate-rammeverk og er effektivt. `nb-whisper-medium` er
> et godt utgangspunkt; bytt til `nb-whisper-large` for best dialektnøyaktighet.

## Førstegangsoppsett: konverter modellen

NB-Whisper må konverteres til CTranslate2-format én gang:

```bash
# Rask røyktest med liten modell:
python setup_model.py --model NbAiLab/nb-whisper-base

# Eller standardmodellen fra config.yaml (nb-whisper-medium):
python setup_model.py
```

Husk at `ct2_mappe` i `config.yaml` må peke på mappen som ble laget.

## Grafisk grensesnitt (enklest)

For et enkelt grensesnitt i nettleseren:

```bash
python app.py
```

Da åpnes `http://127.0.0.1:7860` med to faner:

- **🎙️ Live (nær sanntid):** Snakk, og teksten kommer fortløpende (noen sekunder
  på etterskudd). Når du **stopper** opptaket, lages en full transkripsjon med
  talerskille.
- **📁 Fil eller opptak:** Last opp en lydfil eller ta opp, og trykk *Transkriber*.

Under begge fanene kan du lage **møtereferat / handlingsplan / notat** og laste
ned både transkripsjon (`.md`/`.json`) og resultatet (`.md`). Utdata lagres også
i mappen `gui-utdata/`.

> **Om live-modus:** Talerskille (hvem sa hva) kan ikke gjøres live – pyannote
> trenger hele opptaket. Live gir derfor ren løpende tekst; den diariserte
> transkripsjonen kommer når du stopper. Latensen avhenger av modellstørrelse:
> opplever du live som tregt, bytt til en mindre hovedmodell
> (`nb-whisper-small`) i `config.yaml`.

## Bruk fra kommandolinjen

Hele løypa i ett steg (lyd → transkripsjon → oppsummering):

```bash
python run.py opptak.m4a --type mote     # møtereferat
python run.py notat.m4a  --type notat    # oppsummering av notat
python run.py samtale.m4a --type plan    # handlingsplan
```

Nyttige flagg:

```bash
python run.py notat.m4a --type notat --no-diarize      # dropp talerskille
python run.py opptak.m4a --type mote --kun-transkriber # stopp før sky-API
```

Utdata legges ved siden av lydfilen:
- `opptak.transcript.md` – lesbar transkripsjon (med talere + tidsstempler)
- `opptak.transcript.json` – rådata
- `opptak.motereferat.md` / `.handlingsplan.md` / `.notat.md` – resultatet

### Kjøre stegene hver for seg

```bash
python transcribe.py opptak.m4a                 # kun transkripsjon
python summarize.py opptak.transcript.md --type mote   # kun oppsummering
```

## Konfigurasjon

Alt styres i `config.yaml` (se `config.example.yaml` for full oversikt):
- **modell** – hvilken NB-Whisper-variant (base/small/medium/large)
- **diarisering** – av/på, og evt. antall talere
- **backend** – `anthropic` eller `openai`

## Bytte til lokal LLM

`summarize.py` er bygd med én funksjon per backend (`_oppsummer_anthropic`,
`_oppsummer_openai`). For full lokal drift (f.eks. [Ollama](https://ollama.com))
legger du til en `_oppsummer_ollama`-funksjon og et valg i `oppsummer()`. Da
forlater ingenting maskinen i det hele tatt.

## Flytte til eget repo

Prosjektet er selvstendig. For å gjøre denne mappen om til sitt eget git-repo:

```bash
cd norsk-transkribering
git init
git add .
git commit -m "Første versjon: norsk dialekt-transkribering"
# git remote add origin <ditt-nye-repo> && git push -u origin main
```

## Feilsøking

| Problem | Løsning |
| --- | --- |
| `ct2-transformers-converter: not found` | `pip install -r requirements.txt` |
| Diarisering hoppes over | Sjekk `HF_TOKEN` i `.env` og at du har godtatt pyannote-vilkårene |
| `Fant ikke den konverterte modellen` | Kjør `python setup_model.py` og sjekk `ct2_mappe` i config |
| Tregt på lang lyd | Bruk mindre modell (`nb-whisper-small`) eller sett `compute_type: int8` |
| Feil språk i transkripsjon | Sjekk at `sprak: "no"` i config.yaml |

## Lisens

MIT – se [LICENSE](LICENSE).
