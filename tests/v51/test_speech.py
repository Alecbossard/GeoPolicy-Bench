from io import BytesIO
import wave

import numpy as np
import pytest

from geopolicy_v51.speech import compare, select_gsc, select_timers, to_pcm, translate_transcript


def test_reject_ambiguous_or_unrecognized_transcripts():
    assert translate_transcript("gsc", "move the right one") == "right"
    assert translate_transcript("gsc", "left or right") is None
    assert translate_transcript("gsc", "light") is None
    assert translate_transcript("timers", "start my timer") == "red"
    assert translate_transcript("timers", "set an alarm") == "green"
    assert translate_transcript("timers", "alarm and timer") is None


def test_official_google_selection_reserves_distinct_speakers_and_is_order_stable():
    names = [f"./{label}/{speaker:08x}_nohash_{take}.wav"
             for label in ("left", "right") for speaker in range(8) for take in range(2)]
    cases = select_gsc(names, 3, 10, 123)
    assert cases == select_gsc(reversed(names), 3, 10, 123)
    assert len({case.speaker for case in cases}) == 6
    assert [case.scene_id for case in cases] == list(range(123, 129))
    with pytest.raises(ValueError, match="Insufficient"):
        select_gsc(names, 5, 10, 123)


def test_timers_holds_out_speakers_and_excludes_development_formulations():
    def row(id_, utterance, intent, speaker="two"):
        return {"path": f"test-real/{id_}.wav", "speakerId": speaker, "semantics": repr({"intent": intent}),
                "transcription": utterance, "formatted_transcription": utterance.upper()}

    test = [row(1, "set timer for ten seconds", "SetTimer"),
            row(2, "set timer for ten hours", "SetTimer"),
            row(3, "set my alarm for eight", "SetAlarm")]
    development = [row(4, "set timer for ten seconds", "SetTimer", speaker="one")]
    cases = select_timers(test, development, "frozen", 8)
    assert [case.reference for case in cases] == ["set my alarm for eight", "set timer for ten hours"]
    assert [case.anchor for case in cases] == ["green", "red"]
    assert all(case.speaker == "two" for case in cases)
    with pytest.raises(ValueError, match="speakers overlap"):
        select_timers(test, [row(4, "test", "SetTimer")], "frozen", 8)


def test_pcm_24_bit_data_keeps_signed_values_and_headroom():
    source = BytesIO()
    values = (-8_000_000, -4_000_000, 0, 4_000_000, 8_000_000)
    with wave.open(source, "wb") as file:
        file.setparams((1, 3, 16000, len(values), "NONE", "not compressed"))
        file.writeframes(b"".join(x.to_bytes(3, "little", signed=True) for x in values))
    assert np.array_equal(to_pcm(source.getvalue()), np.array([-8192, -4096, 0, 4096, 8192]))


def test_speech_metrics_separate_transcription_rank_and_physical_success():
    row = {
        "source": "gsc", "origin": "human", "anchor": "left", "inferred_anchor": "left",
        "relevant_rank": 2, "word_errors": 1, "reference_words": 2,
        "outcome": {"physical_success": False},
    }
    result = compare([row])["gsc"]["human"]
    assert result["word_edit_rate"] == .5
    assert result["recall_hits"] == {"1": 0, "3": 1, "5": 1}
    assert result["correct_anchor"] == 1
    assert result["placement_successes"] == 0
