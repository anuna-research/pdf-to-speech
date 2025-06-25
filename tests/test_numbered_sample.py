# tests/test_numbered_sample.py
"""
Extra regression-tests for the real-world sample that contains

    4. EXT. HOTEL CANALSIDE
    13
    DAY
    …

The goals:
  • ensure we still recognise only the true CHARACTER cues (KEN, RAY);
  • verify that a parenthetical “(quietly)” becomes a speaking direction;
  • guarantee that the whole block preceding the first cue is grouped
    into one narrator segment, even though the scene heading is prefixed
    with a number and therefore *is not* matched by the simple INT/EXT
    regex.
"""

from __future__ import annotations
import sys, types, textwrap, importlib
import pytest

# ─────────────────────────────────────────────────────────────────────────────
#  0.  Re-use the same minimal stubs used in the other tests
# ─────────────────────────────────────────────────────────────────────────────
def _add_stub(name: str, attrs: dict | None = None):
    if name in sys.modules:
        return
    parts = name.split(".")
    for i in range(1, len(parts) + 1):
        sub = ".".join(parts[:i])
        if sub not in sys.modules:
            sys.modules[sub] = types.ModuleType(sub)
    if attrs:
        for k, v in (attrs or {}).items():
            setattr(sys.modules[name], k, v)


for m in (
    "fitz", "openai", "yaml",
    "google", "google.cloud", "google.cloud.documentai_v1beta3",
    "google.oauth2", "google.oauth2.service_account",
):
    _add_stub(m)

# pydub.AudioSegment stub
_add_stub("pydub", {"AudioSegment": type("AudioSegment", (), {"silent": staticmethod(lambda duration=0: None)})})

# import the module under test
screenplay_tts = importlib.import_module("screenplay_tts")
SpeechSegment     = screenplay_tts.SpeechSegment
ScreenplayParser  = screenplay_tts.ScreenplayParser
Narrator          = "NARRATOR"

# ─────────────────────────────────────────────────────────────────────────────
#  1.  Test data
# ─────────────────────────────────────────────────────────────────────────────
SAMPLE_RAW = textwrap.dedent(
    """\
    4. EXT. HOTEL CANALSIDE
    13
    DAY
    They arrive at their pretty canalside hotel, KEN looking it
    sover.
    KEN
    Looks quite nice.
    RAY just looks at him.
    5. INT. HOTEL LOBBY - DAY
    A small (five room) family-run place; a breakfast room off
    the lobby, a narrow set of carpeted stairs to the first (and
    only) floor, and a small front desk that nobody's at. KEN
    rings the bell.
    RAY
    Great service.
    KEN
    (quietly)
    Cheer... fucking... up, or I will
    smack you... in your fat...
    fucking... head.
    RAY
    Yeah? You and whose army? Your
    mum's?
    KEN
    Are you twelve years fucking old?
    MARIE, the pretty, heavily pregnant receptionist/owner of
    about thirty, appears behind the desk, obviously having
    heard.
    KEN
    Oh, hello...
    RAY
    No, I'm not twelve years fucking
    old.
    RAY sits, in a mood.
    SHOOTING SCRIPT
    IN BRUGES
    -
    29/12/2006
    """
)

# helper
def _segments(raw=SAMPLE_RAW, vmap=None, dmap=None, narrator=Narrator):
    return ScreenplayParser(raw).to_segments(vmap or {}, dmap or {}, narrator)

# ─────────────────────────────────────────────────────────────────────────────
#  2.  Tests
# ─────────────────────────────────────────────────────────────────────────────
def test_characters_detected_in_sample():
    parser = ScreenplayParser(SAMPLE_RAW)
    assert parser.characters() == ["KEN", "RAY"]   # MARIE mentioned only in action


def test_first_block_is_narrator_even_with_numbered_heading():
    segs = _segments()
    first = segs[0]
    assert first.voice == Narrator
    # The block should start with the scene heading text
    assert first.text.startswith("4. EXT. HOTEL CANALSIDE")
    # and include the “DAY” line that belongs to that heading
    assert "DAY" in first.text.splitlines()[:3]


def test_parenthetical_direction_is_captured():
    segs = _segments(vmap={"KEN": "nova", "RAY": "echo"})   # ★ fixed ★
    # find the dialogue that contains “Cheer... fucking... up…”
    kens = [s for s in segs if s.voice == "nova" and "Cheer..." in s.text][0]
    assert kens.direction == "quietly"
    assert kens.render().startswith("(quietly) Cheer...")


def test_no_false_positive_characters_from_all_caps_lines():
    """
    Lines such as ‘SHOOTING SCRIPT’, dates, dashes etc. must NOT be
    mis-classified as CHARACTERS.
    """
    parser = ScreenplayParser(SAMPLE_RAW)
    forbidden = {"SHOOTING SCRIPT", "IN BRUGES", "DAY"}
    assert forbidden.isdisjoint(parser.characters())
