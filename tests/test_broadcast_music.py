"""Background music of the exported video: the synthesized loop and how the replay's recorder uses it."""

from __future__ import annotations

import base64
import re

import numpy as np
import pytest
from scipy.io import wavfile

from scripts import generate_broadcast_music as gm
from src.app import snap_replay_component as sr
from tests.test_snap_sim import con, games, inputs  # noqa: F401  (fixtures)


@pytest.fixture(scope="module")
def track():
    rate, x = wavfile.read(sr.MUSIC_FILE)
    return rate, x


def test_the_shipped_file_is_a_32_second_stereo_loop(track):
    rate, x = track
    assert rate == 44_100 and x.shape == (32 * 44_100, 2) and x.dtype == np.int16
    y = x / 32768
    assert 0.5 < np.abs(y).max() < 0.95 and np.abs(y.mean(axis=0)).max() < 1e-3      # loud enough, not clipped, no DC
    assert np.corrcoef(y.T)[0, 1] < 0.95                                             # really stereo
    bars = y.reshape(gm.BARS, -1).std(axis=1)
    assert bars.min() > 0.5 * bars.max()                                             # no silent gap, no fade at the ends


def test_the_loop_has_no_seam(track):
    """Last sample -> first sample is a step like any other, in value and in slope."""
    y = track[1] / 32768
    for d in (np.diff(np.vstack([y, y[:1]]), axis=0), np.diff(np.vstack([y, y[:2]]), n=2, axis=0)):
        assert (np.abs(d[-2:]) <= np.percentile(np.abs(d[:-2]), 99, axis=0)).all()


def test_sounds_wrap_around_the_loop():
    x = np.zeros((gm.N, 2))
    gm.place(x, np.ones(100), gm.SECONDS - 40 / gm.RATE)
    assert (x[-40:] > 0).all() and (x[:60] > 0).all() and not x[60:-40].any()


def test_the_script_reproduces_the_shipped_file(track):
    assert np.abs(gm.synthesize().astype(int) - track[1]).max() <= 2                 # rounding may differ between CPUs


def test_replay_mixes_the_music_into_the_recording_only(games):  # noqa: F811
    html = sr.replay_html(games[0], music="media/x.wav")
    assert 'MUSIC_URL = "media/x.wav", MUSIC_GAIN = 0.22,' in html and "🔊 Música ON" in html and "🔇 Música OFF" in html
    assert 'id="music"' in html.split('<div id="ctrl">', 1)[1].split('id="exp"', 1)[0]
    assert "src.loop = true" in html and "createMediaStreamDestination" in html and "ctx.destination" not in html
    export = html.split("async function exportVideo(){", 1)[1].split("\n}\n", 1)[0]
    assert "if (musicOn) try { music = await openMusic(); } catch" in export         # a music failure never stops the video
    assert "stream.addTrack(music.track)" in export and "music.fade(" in export and "music.close()" in export
    assert '",mp4a.40.2"' in html
    assert not re.search(r"__[A-Z_]+__", html)
    assert 'MUSIC_URL = "",' in sr.replay_html(games[0])


def test_music_url_embeds_the_file_outside_streamlit_and_is_optional(tmp_path, monkeypatch):
    f = tmp_path / "m.wav"
    assert sr.music_url(f) == ""
    f.write_bytes(b"RIFF")
    monkeypatch.setattr(sr.runtime, "exists", lambda: False)
    assert base64.b64decode(sr.music_url(f).split("base64,", 1)[1]) == b"RIFF"

    class Broken:
        media_file_mgr = None

    monkeypatch.setattr(sr.runtime, "exists", lambda: True)
    monkeypatch.setattr(sr.runtime, "get_instance", lambda: Broken())
    assert sr.music_url(f).startswith("data:audio/wav;base64,")
