from fakes import FakeEngine, silence, tone

from stt.session import DictationSession


def feed(session, audio, packet=0.1):
    step = int(packet * 16000)
    events = []
    for i in range(0, audio.size, step):
        events += session.feed(audio[i : i + step])
    return events


def test_partial_then_final_on_pause():
    engine = FakeEngine()
    s = DictationSession(engine)
    ev = feed(s, tone(0.2))
    assert [e.type for e in ev] == ["partial", "partial"]
    assert ev[-1].text == "слово слово" and ev[-1].segment == 0
    ev = feed(s, silence(1.0))
    assert [(e.type, e.segment, e.text) for e in ev] == [("final", 0, "Слово, слово.")]
    ev = feed(s, tone(0.1))
    assert ev[0].type == "partial" and ev[0].segment == 1


def test_leading_silence_is_trimmed_but_lead_in_kept():
    engine = FakeEngine()
    s = DictationSession(engine)
    feed(s, silence(5))
    feed(s, tone(0.3))
    s.finish()
    # lead-in (at most twice, before the next trim) and 0.3 s of speech, not 5 s of silence
    assert engine.decoded[0] <= int((s.lead_in_s * 2 + 0.3) * 16000)
    assert engine.decoded[0] >= int((s.lead_in_s + 0.3) * 16000)


def test_finish_without_speech_emits_nothing():
    s = DictationSession(FakeEngine())
    feed(s, silence(2))
    assert s.finish() == []


def test_long_phrase_keeps_streaming_text():
    engine = FakeEngine()
    s = DictationSession(engine, max_final_s=1.0)
    feed(s, tone(1.5))
    ev = s.finish()
    assert ev[0].type == "final" and ev[0].text.startswith("слово слово")
    assert engine.decoded == []


def test_short_pause_ends_long_phrase():
    s = DictationSession(FakeEngine(), pauses=((0.0, 0.8), (1.0, 0.3)))
    feed(s, tone(1.2))
    ev = feed(s, silence(0.4))
    assert [e.type for e in ev] == ["final"]
