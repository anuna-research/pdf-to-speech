#!/usr/bin/env python3
"""
screenplay_tts.py   –  Screenplay PDF  →  multi-voice mp3
Adds voice-direction to every TTS request.
"""

# ───────── stdlib ─────────
import argparse, json, os, re, sys, tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

# ──────── 3rd-party ───────
import fitz                                   # PyMuPDF
import openai, yaml
from google.cloud import documentai_v1beta3 as documentai
from google.oauth2 import service_account
from pydub import AudioSegment


# ═════════════  CONFIG  ═════════════
class Config:
    def __init__(self):
        self.cfg = self._load(); self._validate()

    def g(self, dotted: str, default=None):
        cur = self.cfg
        for part in dotted.split("."):
            cur = cur.get(part) if isinstance(cur, dict) else None
            if cur is None:
                return default
        return cur

    def _load(self):
        p = Path("config.yaml")
        if p.exists():
            return yaml.safe_load(p.read_text())
        return {
            "api": {
                "google": {
                    "project_id": "477817864800",
                    "location":   "us",
                    "processor_id": "f4d47b4644d8d1ab",
                    "credentials_path": os.getenv("GOOGLE_APPLICATION_CREDENTIALS"),
                },
                "openai": {"api_key": os.getenv("OPENAI_API_KEY")},
            },
            "voice": {
                "default_model": "nova",
                "available_models": ["alloy","echo","fable","nova","onyx","shimmer"],
            },
            "processing": {"max_chunk_size": 3000, "max_single_doc_pages": 15},
        }

    def _validate(self):
        for k in [
            "api.openai.api_key",
            "api.google.credentials_path",
            "api.google.project_id",
            "api.google.location",
            "api.google.processor_id",
        ]:
            if not self.g(k):
                raise ValueError(f"Missing config value: {k}")


###############################################################################
# Fountain-aware, OCR-tolerant parser                                         #
###############################################################################
from dataclasses import dataclass
import re
from typing import Dict, List


@dataclass
class SpeechSegment:
    text: str
    voice: str
    direction: str = ""

    def render(self) -> str:
        return f"({self.direction}) {self.text}" if self.direction else self.text


class ScreenplayParser:
    # ---------- regex helpers ----------
    _SCENE_RE = re.compile(r"^\s*(INT|EXT|EST|I\/E)(\.|\s)", re.I)
    _CAPS_RE = re.compile(r"^[A-Z ]{3,40}$")
    _TRANS_RE = re.compile(r".+\bTO:\s*$")
    _PAREN_RE = re.compile(r"^\s*\(")
    _CONT_RE  = re.compile(r"^[A-Z ]+\s*\(CONT[' ]?D\)\s*$")

    # words that never start a CHARACTER cue
    _HEADING_WORDS = {
        "INT", "EXT", "EST", "I/E", "AT", "IN", "ON", "OFF",
        "INSIDE", "OUTSIDE", "EARLIER", "LATER",
        "AMONGST", "THE", "A", "AN", "TITLE"
    }

    def __init__(self, raw: str):
        self.lines: List[str] = [ln.rstrip() for ln in raw.splitlines()]

    # ------------------------------------------------------------------ #
    #  Public helpers
    # ------------------------------------------------------------------ #
    def characters(self) -> List[str]:
        return sorted(
            {self.lines[i].strip() for i in range(len(self.lines)) if self._is_character(i)}
        )

    def first_appearances(self, span: int = 5) -> Dict[str, str]:
        found = {}
        for i, ln in enumerate(self.lines):
            name = ln.strip()
            if name in found or not self._is_character(i):
                continue
            before = "\n".join(self.lines[max(0, i - span): i])
            after = "\n".join(self.lines[i + 1: i + 1 + span])
            found[name] = f"{before}\n{name}\n{after}"
            if len(found) == len(self.characters()):
                break
        return found

    # ------------------------------------------------------------------ #
    #  Main splitter
    # ------------------------------------------------------------------ #
    def to_segments(self, voice_map, dir_map, narrator_voice):
        segs: list[SpeechSegment] = []
        i, n = 0, len(self.lines)

        def add(txt: str, voice: str, direction: str = ""):
            txt = txt.strip()
            if txt:
                segs.append(SpeechSegment(txt, voice, direction))

        while i < n:
            start_i = i                                    # ⇐ NEW

            # 1. blanks ------------------------------------------------------
            if self._is_blank(i):
                i += 1
                continue

            # 2. continued cue ----------------------------------------------
            if self._is_continued_cue(i):
                blk = [self.lines[i]]
                i += 1
                while i < n and not self._is_blank(i):
                    blk.append(self.lines[i]); i += 1
                add("\n".join(blk), narrator_voice)
                continue

            # 3. scene / transition -----------------------------------------
            if self._is_scene(i) or self._is_transition(i):
                blk = [self.lines[i]]
                i += 1
                while i < n and not self._is_blank(i):
                    blk.append(self.lines[i]); i += 1
                add("\n".join(blk), narrator_voice)
                continue

            # 4. CHARACTER dialogue -----------------------------------------
            if self._is_character(i):
                cue = self.lines[i].strip()
                voice = voice_map.get(cue, narrator_voice)
                direction = dir_map.get(cue, "")
                i += 1

                # parenthetical(s)
                while i < n and self._is_parenthetical(i):
                    ptxt = self.lines[i].strip("() ").strip()
                    direction = f"{direction}. {ptxt}" if direction else ptxt
                    i += 1

                # dialogue
                blk, blank_seen = [], False
                while i < n:
                    if self._is_character(i) or self._is_scene(i) or self._is_transition(i):
                        break
                    if self._is_blank(i):
                        if blank_seen:
                            i += 1
                            break
                        j = i + 1
                        while j < n and self._is_blank(j):
                            j += 1
                        if j < n and not self._is_parenthetical(j):
                            blank_seen = True
                        blk.append("")
                        i += 1
                        continue
                    blank_seen = False
                    blk.append(self.lines[i]); i += 1
                add("\n".join(blk), voice, direction)
                continue

            # 5. orphan ALL-CAPS token --------------------------------------
            if self._CAPS_RE.fullmatch(self.lines[i].strip()):
                i += 1
                continue

            # 6. action / description ---------------------------------------
            blk = []
            while i < n and not (
                self._is_blank(i)
                or self._is_character(i)
                or self._is_scene(i)
                or self._is_transition(i)
                or self._is_continued_cue(i)
            ):
                blk.append(self.lines[i]); i += 1
            add("\n".join(blk), narrator_voice)

            # 7. fail-safe: always advance ----------------------------------
            if i == start_i:                              # ⇐ NEW
                i += 1                                   # ⇐ NEW

        return segs

    # ------------------------------------------------------------------ #
    #  tiny element helpers
    # ------------------------------------------------------------------ #
    def _is_blank(self, idx: int) -> bool:
        return not self.lines[idx].strip()

    def _is_scene(self, idx: int) -> bool:
        return bool(self._SCENE_RE.match(self.lines[idx]))

    def _is_continued_cue(self, idx: int) -> bool:              
        return bool(self._CONT_RE.match(self.lines[idx]))

    def _is_transition(self, idx: int) -> bool:
        ln = self.lines[idx].strip()
        return ln.endswith(" TO:") or bool(self._TRANS_RE.fullmatch(ln))

    def _is_parenthetical(self, idx: int) -> bool:
        return bool(self._PAREN_RE.match(self.lines[idx]))

    def _is_character(self, idx: int) -> bool:
        ln = self.lines[idx].strip()

        if not self._CAPS_RE.fullmatch(ln):
            return False
        if "." in ln or len(ln.split()) > 4:
            return False
        if ln.split()[0] in self._HEADING_WORDS:   # filters THE, INSIDE, etc.
            return False

        # must be followed by dialogue / parenthetical
        j = idx + 1
        while j < len(self.lines) and self._is_blank(j):
            j += 1
        if j >= len(self.lines):
            return False
        if not (self._is_parenthetical(j) or re.search(r"[a-z]", self.lines[j])):
            return False

        # lenient predecessor rule: blank OR previous line ends with punctuation
        if idx == 0:
            return False
        if self._is_blank(idx - 1):
            return True
        return self.lines[idx - 1].strip()[-1:] in ".:;!?)]"


# ═════════════  GOOGLE OCR  ═════════════
class GoogleOCR:
    def __init__(self,cfg:Config):
        creds=service_account.Credentials.from_service_account_file(
            cfg.g("api.google.credentials_path"))
        self.cli=documentai.DocumentProcessorServiceClient(credentials=creds)
        self.name=(f"projects/{cfg.g('api.google.project_id')}/"
                   f"locations/{cfg.g('api.google.location')}/"
                   f"processors/{cfg.g('api.google.processor_id')}")
        self.max_single=cfg.g("processing.max_single_doc_pages",15)

    def _process(self,pdf)->str:
        with open(pdf,"rb") as f:
            raw={"content":f.read(),"mime_type":"application/pdf"}
        r=self.cli.process_document(request={"name":self.name,"raw_document":raw})
        return r.document.text

    def pdf_to_text(self,pdf:str)->str:
        with fitz.open(pdf) as doc:
            if len(doc)<=self.max_single: return self._process(pdf)
            parts=[]
            with tempfile.TemporaryDirectory() as td:
                for p in range(len(doc)):
                    tmp=Path(td)/f"p{p+1}.pdf"
                    s=fitz.open(); s.insert_pdf(doc,from_page=p,to_page=p); s.save(tmp)
                    parts.append(self._process(tmp))
            return "\n".join(parts)


# ═══════  GPT VOICE PLANNER  ════════
class VoicePlanner:
    def __init__(self, cfg: Config):
        openai.api_key = cfg.g("api.openai.api_key")
        self.voices = cfg.g("voice.available_models")

    def _ensure_dict(self, obj):
        """
        Keep json-decoding until the result is no longer a str.
        Handles the double-encoding that sometimes happens when we ask
        for a json_object response.
        """
        while isinstance(obj, str):
            obj = json.loads(obj)
        return obj if isinstance(obj, dict) else {}

    def plan(
        self, characters: List[str], introductions: Dict[str, str]
    ) -> Dict[str, Tuple[str, str]]:
        if not characters:
            return {}

        sys_prompt = (
            "You are casting TTS voices. For each character choose one of the "
            "available voices and give a ≤12-word direction. "
            "Return ONLY a JSON object."
        )

        try:
            resp = openai.chat.completions.create(
                model="gpt-4o-mini",
                response_format={"type": "json_object"},
                temperature=0.4,
                max_tokens=600,
                messages=[
                    {"role": "system", "content": sys_prompt},
                    {
                        "role": "user",
                        "content": json.dumps(
                            {
                                "available_voices": self.voices,
                                "characters": characters,
                                "introductions": introductions,
                            },
                            ensure_ascii=False,
                        ),
                    },
                ],
            )

            # --- NEW ---  robust JSON parsing
            mapping = self._ensure_dict(resp.choices[0].message.content)

        except Exception as e:
            print(f"⚠️  voice-planning failed ({e}) – fallback.", file=sys.stderr)
            mapping = {}

        # fallback / sanitise
        result = {}
        for i, name in enumerate(characters):
            voice = mapping.get(name, {}).get("voice") or self.voices[i % len(self.voices)]
            direction = mapping.get(name, {}).get("direction", "")
            result[name] = (voice, direction)

        return result

# ═════════════  OPENAI  TTS  ═════════════
class OpenAITTS:
    def __init__(self,cfg:Config):
        openai.api_key = cfg.g("api.openai.api_key")
        self.max_chunk = cfg.g("processing.max_chunk_size",3000)

    def _split(self,t:str)->List[str]:
        if len(t)<=self.max_chunk: return [t]
        parts,rest=[],t
        while len(rest)>self.max_chunk:
            idx=rest.rfind(" ",0,self.max_chunk)
            idx=idx if idx!=-1 else self.max_chunk
            parts.append(rest[:idx]); rest=rest[idx+1:]
        parts.append(rest); return parts

    def speak(self,text:str,voice:str)->AudioSegment|None:
        audio=AudioSegment.silent(duration=0)
        for chunk in self._split(text):
            try:
                r=openai.audio.speech.create(
                    model="tts-1",
                    voice=voice,
                    input=chunk,
                    response_format="mp3")
                with tempfile.NamedTemporaryFile(suffix=".mp3",delete=False) as tf:
                    tf.write(r.content)
                    seg=AudioSegment.from_mp3(tf.name)
                os.unlink(tf.name); audio+=seg
            except Exception as e:
                print(f"⚠️  TTS failed (voice={voice}): {e}",file=sys.stderr)
        return audio if len(audio) else None


# ═════════════  ORCHESTRATOR  ═════════════
class ScreenplayTTS:
    def __init__(self,cfg:Config):
        self.cfg=cfg
        self.ocr=GoogleOCR(cfg)
        self.tts=OpenAITTS(cfg)
        self.planner=VoicePlanner(cfg)

    def convert(self,pdf:str)->Tuple[AudioSegment|None,Dict[str,Tuple[str,str]]]:
        print("1) OCR …"); text=self.ocr.pdf_to_text(pdf)
        print("2) Parse …"); sp=ScreenplayParser(text); chars=sp.characters()
        print("   characters:",", ".join(chars) or "none")

        print("3) Voice casting …")
        cast=self.planner.plan(chars, sp.first_appearances())
        narrator=self.cfg.g("voice.default_model","nova")
        vmap={c:cast[c][0] for c in cast}
        dmap={c:cast[c][1] for c in cast}
        for c in chars:
            v,d=cast[c]; print(f"     {c:>15} → {v:<7} {f'({d})' if d else ''}")

        print("4) Build segments …")
        segs=sp.to_segments(vmap, dmap, narrator)

        print("5) Synthesise …")
        final=AudioSegment.silent(duration=0)
        for i,seg in enumerate(segs,1):
            sys.stdout.write(f"\r   segment {i}/{len(segs)}  voice={seg.voice:<7}")
            sys.stdout.flush()
            au=self.tts.speak(seg.render(), seg.voice)
            final += au if au else AudioSegment.silent(0)
        print()
        return final, cast


# ═════════════  CLI  ═════════════
def main():
    ap=argparse.ArgumentParser(description="Screenplay PDF → multi-voice mp3")
    ap.add_argument("-i","--input", required=True, help="PDF screenplay file")
    ap.add_argument("-o","--output",required=True, help="output mp3")
    args=ap.parse_args()
    try:
        cfg=Config(); conv=ScreenplayTTS(cfg)
        audio,_=conv.convert(args.input)
        if audio and len(audio):
            audio.export(args.output, format="mp3")
            print(f"\n✅  saved: {args.output}")
        else:
            print("❌  no audio produced.")
    except Exception as e:
        print(f"\nERROR: {e}",file=sys.stderr); sys.exit(1)

if __name__=="__main__":
    main()
