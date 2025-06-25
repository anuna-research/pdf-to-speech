# tests/test_screenplay_parser.py
"""
Unit tests for screenplay_tts.ScreenplayParser

The real screenplay_tts module depends on heavyweight 3rd-party
libraries (openai, PyMuPDF, google-cloud, pydub …).  We stub them
before import so the parser can be tested in complete isolation.
"""
from __future__ import annotations
import sys, types
import pytest

# ---------------------------------------------------------------------------
# 1.  Stub external libraries so screenplay_tts can be imported everywhere
# ---------------------------------------------------------------------------
def _add_stub(fullname: str, attrs: dict | None = None) -> None:
    """
    Register a dummy module (and all parent packages) under *fullname* in
    sys.modules.  *attrs* (optional) adds dummy attributes to the module.
    """
    if fullname in sys.modules:                       # already real or stubbed
        return

    parts = fullname.split(".")
    for i in range(1, len(parts) + 1):
        sub = ".".join(parts[:i])
        if sub not in sys.modules:
            sys.modules[sub] = types.ModuleType(sub)

    if attrs:
        for k, v in attrs.items():
            setattr(sys.modules[fullname], k, v)


# lightweight stubs ----------------------------------------------------------
for name in (
    "fitz", "openai", "yaml",
    "google", "google.cloud", "google.cloud.documentai_v1beta3",
    "google.oauth2", "google.oauth2.service_account",
):
    _add_stub(name)

# openai.chat & .audio have call-time attributes; they are never executed in
# these tests, but we give them light façades so that attribute access works.
import types as _t
sys.modules["openai"].chat   = _t.ModuleType("openai.chat")
sys.modules["openai"].audio  = _t.ModuleType("openai.audio")
sys.modules["openai"].audio.speech = _t.ModuleType("openai.audio.speech")
sys.modules["openai"].chat.completions = _t.ModuleType("openai.chat.completions")

# pydub.AudioSegment stub ----------------------------------------------------
_audio_seg_cls = type(
    "AudioSegment", (), {"silent": staticmethod(lambda duration=0: None)}
)
_add_stub("pydub", {"AudioSegment": _audio_seg_cls})

# finally: import the module under test --------------------------------------
import importlib
screenplay_tts = importlib.import_module("screenplay_tts")
SpeechSegment   = screenplay_tts.SpeechSegment
ScreenplayParser = screenplay_tts.ScreenplayParser

# ---------------------------------------------------------------------------
# 2.  Convenience helpers
# ---------------------------------------------------------------------------
Narrator = "NARRATOR"


def segments(
    raw: str,
    voice_map: dict[str, str] | None = None,
    dir_map:   dict[str, str] | None = None,
    narrator:  str = Narrator,
):
    """A quick wrapper around ScreenplayParser.to_segments"""
    parser = ScreenplayParser(raw)
    return parser.to_segments(voice_map or {}, dir_map or {}, narrator)


def seg_strs(segs):
    """Return only the spoken text of each SpeechSegment - easier to read in asserts"""
    return [s.text for s in segs]


# ---------------------------------------------------------------------------
# 3.  Tests
# ---------------------------------------------------------------------------

def test_character_detection_simple():
    raw = """\
INT. KITCHEN - DAY

MARY
Hello Bob.
"""
    parser = ScreenplayParser(raw)
    assert parser.characters() == ["MARY"]


def test_first_appearances_gives_context():
    raw = """\
The sun blazes overhead.

INT. DESERT - NOON

JOE
Water...
"""
    parser = ScreenplayParser(raw)
    intro = parser.first_appearances()
    # Should contain the whole 5-line window and include the name line itself
    assert "JOE" in intro
    assert "Water..." in intro["JOE"]


def test_scene_heading_and_dialogue_segmentation():
    raw = """\
INT. KITCHEN - NIGHT

MARY
Hello Bob.

"""
    vmap = {"MARY": "alice"}
    segs = segments(raw, vmap)
    assert len(segs) == 2

    # 1st = scene heading  → narrator
    assert segs[0].voice == Narrator
    assert segs[0].text == "INT. KITCHEN - NIGHT"

    # 2nd = dialogue
    assert segs[1].voice == "alice"
    assert segs[1].text == "Hello Bob."


def test_parenthetical_becomes_direction():
    raw = """\
The alley is empty.

BOB
(whispering)
I saw it.

"""
    vmap = {"BOB": "echo"}
    segs = segments(raw, vmap)
    assert len(segs) == 2               # action + dialogue

    bob_seg = segs[1]
    assert bob_seg.voice == "echo"
    assert bob_seg.text == "I saw it."
    assert bob_seg.direction == "whispering"
    # Render helper
    assert bob_seg.render() == "(whispering) I saw it."


def test_double_blank_terminates_dialogue():
    raw = """\
EXT. GARDEN - DAY

ALICE
It's so quiet. Isn't it?

BOB
Absolutely.

"""
    vmap = {"ALICE": "nova", "BOB": "echo"}
    segs = segments(raw, vmap)

    # order: heading / Alice / Bob
    a_txt = "It's so quiet. Isn't it?"
    assert segs[1].text == a_txt
    assert segs[1].voice == "nova"
    assert segs[2].text == "Absolutely."
    assert segs[2].voice == "echo"


def test_transition_is_treated_as_narrator():
    raw = """\
The phone rings.

CUT TO:

INT. STUDY - CONTINUOUS

JANE
Hello?
"""
    segs = segments(raw)
    texts = seg_strs(segs)

    # transition (‘CUT TO:’) and heading each get own narrator chunk
    assert texts[1] == "CUT TO:"
    assert segs[1].voice == Narrator


def test_character_after_punctuation_is_allowed():
    raw = """\
Thunder crashes.

— ANDY

ANDY

We're doomed!
"""
    # Leading em-dash line ends in punctuation, so the cue that follows must
    # still be detected as CHARACTER.
    vmap = {"ANDY": "fable"}
    segs = segments(raw, vmap)
    assert len(segs) == 3                          # action / cue line (ignored) / dialogue
    assert segs[-1].voice == "fable"
    assert segs[-1].text == "We're doomed!"


@pytest.mark.parametrize(
    "bad_name",
    [
        "INT",     # scene heading keyword
        "THE DOG", # starts with forbidden word "THE"
        "TO:",     # looks like a transition
    ],
)
def test_non_character_all_caps_are_ignored(bad_name):
    raw = f"""\
Something happens.

{bad_name}

More stuff.
"""
    parser = ScreenplayParser(raw)
    assert bad_name not in parser.characters()
