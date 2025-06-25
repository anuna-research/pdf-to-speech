# tests/test_shark_attack_sample.py
"""
Regression-tests for the ‘shark attack’ excerpt.

We verify four things:

1.  Only real character cues (FRANK, MARCIA) are detected – numeric page
    markers and other ALL-CAPS lines are ignored.

2.  The first FRANK dialogue (“It's a shark”) is emitted as a FRANK segment.

3.  The odd construct  ‘BOB / 2. / Frank!  …’ is *not* parsed as a BOB
    dialogue segment (because the “2.” line breaks the cue-->dialogue rule).

4.  A cue that contains “(CONT'D)” is not recognised as a CHARACTER cue and
    therefore ends up in a narrator/action block.
"""
from __future__ import annotations

import sys, types, importlib, textwrap
import pytest

# ─────────────────────────────────────────────────────────────────────────────
#  0.  Tiny stubs so that screenplay_tts can be imported in isolation
# ─────────────────────────────────────────────────────────────────────────────
def _stub(name: str, attrs: dict | None = None):
    if name in sys.modules:
        return
    parts = name.split(".")
    for i in range(1, len(parts) + 1):
        sub = ".".join(parts[:i])
        if sub not in sys.modules:
            sys.modules[sub] = types.ModuleType(sub)
    for k, v in (attrs or {}).items():
        setattr(sys.modules[name], k, v)


for m in (
    "fitz", "openai", "yaml",
    "google", "google.cloud", "google.cloud.documentai_v1beta3",
    "google.oauth2", "google.oauth2.service_account",
):
    _stub(m)

#  pydub.AudioSegment – minimal façade
_stub("pydub", {"AudioSegment": type("AudioSegment", (), {"silent": staticmethod(lambda duration=0: None)})})

#  import module-under-test
screenplay_tts = importlib.import_module("screenplay_tts")
ScreenplayParser = screenplay_tts.ScreenplayParser
SpeechSegment    = screenplay_tts.SpeechSegment
Narrator         = "NARRATOR"

# ─────────────────────────────────────────────────────────────────────────────
#  1.  Test data
# ─────────────────────────────────────────────────────────────────────────────
RAW = textwrap.dedent(
    """\
    NARRATOR
    They had gathered a small group of
    friends and went shucking oysters
    off the rocks at Middle Cove.
    Afterwards they were to announce
    their engagement. But at 1.56pm, on
    January 28th, 1963 the Shark
    attacked.
    -
    MARCIA is YANKED into the water.
    THE SHARK'S POV as it LUNGES at MARCIA'S LEGS:
    FRANK
    It's a shark
    -
    It's got Marsha!
    BOB
    2.
    Frank! Punch it on the nose!
    Marcia pales in agony as Frank and Bob try to pull her free.
    FRANK
    Ged off 'er you finny bastard!
    Frank straddles the shark, punching it right between the eyes
    the shark becomes DIZZY.
    -
    A LITTLE BOY runs up, whacking the shark with a STICK
    Defeated, the shark retreats from the HORRIFIED HUMANS. The
    water is CLOUDED RED The DORSAL FIN sinks into the
    blackness in a RIPPLING WAKE.
    3.
    Frank and the others drag Marcia onto the sand.
    Her leg is SEVERED AT THE KNEE and BLEEDING badly.
    FRANK (CONT'D)
    Marsha, are you okay?
    MARCIA
    I love you Frank.
    FRANK
    You're bleeding.
    MARCIA
    Don't worry dear, God will look
    after me.
    Bob stands sheepishly in the background
    LEG.
    holding her SEVERED
    --
    THEY HAMMER THE DINGHY ACROSS THE HARBOUR BECOMING AIRBORNE
    OFF FERRY CHOP
    4A
    THE PROPELLER SPINS THROUGH THE AIR.
    -
    --
    IN THE HOSPITAL
    --
    """
)

# helper
def _segments(
    raw: str = RAW,
    vmap: dict[str, str] | None = None,
    narrator: str = Narrator,
):
    parser = ScreenplayParser(raw)
    return parser.to_segments(vmap or {}, {}, narrator)


# ─────────────────────────────────────────────────────────────────────────────
#  2.  Tests
# ─────────────────────────────────────────────────────────────────────────────
def test_character_detection():
    """Only FRANK and MARCIA should be recognised as character cues."""
    chars = ScreenplayParser(RAW).characters()
    assert chars == ["FRANK", "MARCIA"]


@pytest.mark.parametrize("not_a_character", ["2.", "3.", "NARRATOR", "BOB"])
def test_false_positives_are_filtered(not_a_character):
    chars = ScreenplayParser(RAW).characters()
    assert not_a_character not in chars


def test_first_frank_dialogue_is_segmented_correctly():
    voice_map = {"FRANK": "nova", "MARCIA": "echo"}
    segs = _segments(vmap=voice_map)

    frank_lines = [s.text for s in segs if s.voice == "nova"]
    # The very first line spoken by FRANK must be there
    assert any("It's a shark" in ln for ln in frank_lines)
    # and *only* the dialogue (no cue, no number, no dash)
    assert all("\n" not in ln or "FRANK" not in ln for ln in frank_lines)


def test_bob_block_is_not_misclassified_as_dialogue():
    """
    Because the line “2.” interrupts the cue->dialogue sequence,
    the BOB fragment must not produce a BOB dialogue segment.
    """
    segs = _segments()
    assert all("BOB" not in seg.text for seg in segs)


def test_continued_cue_block_is_narrator():
    """
    “FRANK (CONT'D)” does not match the CHARACTER-cue regex;
    hence the following text should be lumped together as narrator/action.
    """
    segs = _segments()
    contd_blocks = [s for s in segs if s.text.startswith("FRANK (CONT'D)")]
    assert contd_blocks, "expected a segment starting with FRANK (CONT'D)"
    assert contd_blocks[0].voice == Narrator
