"""Synthesize the background music of the exported replay video: ``assets/audio/nfl_bg_music.wav``.

    python scripts/generate_broadcast_music.py                 # rewrites the default file
    python scripts/generate_broadcast_music.py --out other.wav --seed 7

An original instrumental in a sports-broadcast style: 16 bars of 4/4 at 120 BPM in D minor (exactly 32 s, 44.1 kHz,
16-bit stereo), with deep stadium drums, a pulsing eighth-note bass, soft synth-brass chords and, in the second half, a
horn line. Only numpy and scipy; the same seed always gives the same file.

The loop has no seam by construction, not by a crossfade: every sound is written on a circular buffer (what rings past
the last sample continues at the first one) and every filter and the reverb are circular convolutions.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy import fft
from scipy.io import wavfile

RATE = 44_100
BPM, BARS = 120, 16
BEAT = 60 / BPM
SECONDS = BARS * 4 * BEAT
N = round(SECONDS * RATE)
DEFAULT_OUT = Path(__file__).resolve().parents[1] / "assets" / "audio" / "nfl_bg_music.wav"
PEAK = 10 ** (-1.5 / 20)                     # -1.5 dBFS
REVERB_S, REVERB_MIX = 1.6, 0.20

# one chord per bar (MIDI notes of the brass voicing) and its bass root; the eight bars are played twice
CHORDS = [((50, 57, 62, 65), 38), ((50, 58, 62, 65), 34), ((48, 57, 60, 65), 41), ((48, 55, 60, 64), 36),
          ((50, 57, 62, 65), 38), ((50, 58, 62, 65), 34), ((50, 55, 58, 62), 43), ((49, 57, 61, 64), 33)]
# horn line of the second half: (bar, beat, length in beats, MIDI note)
THEME = [(8, 0, 1.5, 69), (8, 1.5, 0.5, 67), (8, 2, 2, 69), (9, 0, 1.5, 70), (9, 1.5, 0.5, 69), (9, 2, 2, 65),
         (10, 0, 1.5, 72), (10, 1.5, 0.5, 70), (10, 2, 2, 69), (11, 0, 3, 67), (11, 3, 1, 64),
         (12, 0, 1.5, 69), (12, 1.5, 0.5, 72), (12, 2, 2, 74), (13, 0, 2, 74), (13, 2, 2, 70),
         (14, 0, 2, 70), (14, 2, 1, 69), (14, 3, 1, 67), (15, 0, 3, 69)]


def hz(midi: float) -> float:
    return 440.0 * 2 ** ((midi - 69) / 12)


def at(bar: float, beat: float = 0.0) -> float:
    return (bar * 4 + beat) * BEAT


def place(track: np.ndarray, sound: np.ndarray, start: float, gain: float = 1.0, pan: float = 0.0) -> None:
    """Add ``sound`` (mono) to the circular stereo ``track`` at ``start`` seconds, equal-power ``pan`` in [-1, 1]."""
    a, i = (pan + 1) * np.pi / 4, round(start * RATE) % N
    stereo = sound[:, None] * (gain * np.sqrt(2) * np.array([np.cos(a), np.sin(a)]))
    head = min(len(sound), N - i)
    track[i:i + head] += stereo[:head]
    track[:len(sound) - head] += stereo[head:]                # what rings past the end goes on at the start


def band(x: np.ndarray, low: float | None = None, high: float | None = None, order: int = 2) -> np.ndarray:
    """Zero-phase Butterworth-shaped high-pass at ``low`` and low-pass at ``high`` Hz, circular over ``x``."""
    f = fft.rfftfreq(len(x), 1 / RATE)
    g = np.ones_like(f)
    if high:
        g /= np.sqrt(1 + (f / high) ** (2 * order))
    if low:
        g *= (f / low) ** order / np.sqrt(1 + (f / low) ** (2 * order))
    return fft.irfft(fft.rfft(x, axis=0) * (g if x.ndim == 1 else g[:, None]), len(x), axis=0)


def _time(seconds: float) -> np.ndarray:
    return np.arange(round(seconds * RATE)) / RATE


def _edges(x: np.ndarray, attack: float, release: float) -> np.ndarray:
    """Raised-cosine fade in / out, so no sound starts or stops with a click."""
    a, r = (max(round(s * RATE), 1) for s in (attack, release))
    x = x.copy()
    x[:a] *= 0.5 - 0.5 * np.cos(np.pi * np.arange(a) / a)
    x[-r:] *= 0.5 + 0.5 * np.cos(np.pi * np.arange(1, r + 1) / r)
    return x


# ---------------------------------------------------------------------------------- instruments
def drum(rng: np.random.Generator, low: float, sweep: float, decay: float, noise: float, seconds: float = 1.1) -> np.ndarray:
    """A big skin: a sine falling from ``low + sweep`` to ``low`` Hz plus the thud of the stick."""
    t = _time(seconds)
    body = np.sin(2 * np.pi * (low * t + sweep * 0.045 * (1 - np.exp(-t / 0.045)))) * np.exp(-t / decay)
    skin = 0.35 * np.sin(2 * np.pi * low * 1.59 * t) * np.exp(-t / (decay * 0.45))
    stick = band(rng.standard_normal(len(t)), 150, 2200) * np.exp(-t / 0.03) * noise
    return _edges(np.tanh(1.4 * (body + skin + stick)), 0.002, 0.08)


def snare(rng: np.random.Generator) -> np.ndarray:
    """Stadium backbeat: a wide clap-like burst over a low tom."""
    t = _time(0.7)
    hits = sum(np.where(t >= d, np.exp(-(t - d) / 0.012), 0) for d in (0, 0.011, 0.023)) + 0.9 * np.exp(-t / 0.13)
    return _edges(band(rng.standard_normal(len(t)), 500, 5200) * hits * 0.55 + 0.6 * np.sin(2 * np.pi * 172 * t) * np.exp(-t / 0.09), 0.001, 0.1)


def shaker(rng: np.random.Generator) -> np.ndarray:
    t = _time(0.09)
    return _edges(band(rng.standard_normal(len(t)), 6000, 11000) * np.exp(-t / 0.022), 0.003, 0.02)


def swell(rng: np.random.Generator, seconds: float) -> np.ndarray:
    """Cymbal-like noise rising into the next downbeat."""
    t = _time(seconds)
    return _edges(band(rng.standard_normal(len(t)), 2500, 9000) * (t / seconds) ** 3, 0.05, 0.05)


def saws(rng: np.random.Generator, freq: float, seconds: float, cents: tuple[float, ...], bright: np.ndarray | float) -> np.ndarray:
    """Detuned band-limited sawtooths, summed harmonic by harmonic; ``bright`` (Hz, may move in time) rolls the high ones off."""
    t = _time(seconds)
    out, roll = np.zeros(len(t)), (freq / bright) ** 4
    for c in cents:
        step = np.exp(2j * np.pi * freq * 2 ** (c / 1200) * t)
        turn = np.ones(len(t), complex)                       # step ** k: a product is far cheaper than a sine
        for k in range(1, int(min(6000 / freq, 40)) + 1):
            turn *= step
            out += (turn * np.exp(1j * rng.uniform(0, 2 * np.pi))).imag / (k * np.sqrt(1 + k ** 4 * roll))
    return out / len(cents)


def bass(rng: np.random.Generator, note: int, seconds: float) -> np.ndarray:
    t = _time(seconds)
    x = saws(rng, hz(note), seconds, (-4, 4), 180 + 650 * np.exp(-t / 0.07)) + 0.8 * np.sin(2 * np.pi * hz(note) * t)
    return _edges(np.tanh(1.3 * x) * np.exp(-t / 0.22), 0.004, 0.03)


def brass(rng: np.random.Generator, note: int, seconds: float, attack: float = 0.09, top: float = 1500) -> np.ndarray:
    """Soft synth brass: the tone opens after the attack, like a section leaning into the note."""
    t = _time(seconds)
    bright = 350 + (top - 350) * (1 - np.exp(-t / (attack * 1.6))) * (0.65 + 0.35 * np.exp(-t / 0.7))
    return _edges(saws(rng, hz(note), seconds, (-7, 0, 6), bright), attack, min(0.35, seconds * 0.3))


# ---------------------------------------------------------------------------------- arrangement
def drums_track(rng: np.random.Generator) -> np.ndarray:
    x = np.zeros((N, 2))
    kick, tom_l, tom_h, clap, tick = drum(rng, 46, 90, 0.33, 0.25), drum(rng, 72, 45, 0.28, 0.5), drum(rng, 98, 50, 0.22, 0.5), snare(rng), shaker(rng)
    for bar in range(BARS):
        second = bar >= BARS // 2
        for beat, g in ((0, 1.0), (0.75, 0.55), (2.5, 0.8)) + (((3.5, 0.5),) if bar % 2 else ()):
            place(x, kick, at(bar, beat), 0.95 * g)
        place(x, clap, at(bar, 2), 0.55 if second else 0.45)
        for beat, g in ((1, 0.35), (1.5, 0.5), (3, 0.45), (3.25, 0.3)):
            place(x, tom_l, at(bar, beat), 0.55 * g, -0.35)
        place(x, tom_h, at(bar, 3.75), 0.25, 0.4)
        for k in range(16 if second else 8):
            step = k / 4 if second else k / 2
            place(x, tick, at(bar, step), 0.10 * (1.0 if step % 1 else 0.6), 0.5 if k % 2 else -0.5)
    for bar in (7, 15):                                       # fills into the second half and back into the loop
        for k in range(8):
            place(x, tom_h if k < 4 else tom_l, at(bar, 2 + k / 4), 0.30 + 0.04 * k, 0.5 - k / 7)
        s = swell(rng, 2 * BEAT)
        place(x, s, at(bar, 2), 0.16)
    return x


def bass_track(rng: np.random.Generator) -> np.ndarray:
    x = np.zeros((N, 2))
    notes = {n: bass(rng, n, BEAT / 2) for root in sorted({c[1] for c in CHORDS}) for n in (root, root + 12)}
    for bar in range(BARS):
        root = CHORDS[bar % 8][1]
        for k, g in enumerate((1.0, 0.6, 0.75, 0.65, 0.95, 0.6, 0.8, 0.7)):
            place(x, notes[root + (12 if k in (3, 7) else 0)], at(bar, k / 2), 0.42 * g)
    return x


def brass_track(rng: np.random.Generator) -> np.ndarray:
    x = np.zeros((N, 2))
    for bar in range(BARS // 2):                              # both halves share the chords
        for note, pan in zip(CHORDS[bar][0], (-0.6, -0.2, 0.25, 0.6)):
            pad, stab = brass(rng, note, 4.3 * BEAT, 0.12), brass(rng, note + 12, 0.45 * BEAT, 0.02, 1900)
            for b in (bar, bar + BARS // 2):
                place(x, pad, at(b), 0.17, pan)
                for beat in (2.5, 3.0) if bar % 2 else ():    # answering stabs
                    place(x, stab, at(b, beat), 0.09, -pan)
    for bar, beat, length, note in THEME:
        for pitch, g, pan in ((note, 0.24, 0.12), (note - 12, 0.14, -0.15)):
            place(x, brass(rng, pitch, (length + 0.12) * BEAT, 0.05, 2100), at(bar, beat), g, pan)
    return x


def reverb(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """A hall tail (decaying noise, darker with time, different on each side), convolved around the loop."""
    t = _time(REVERB_S)
    out = np.empty_like(x)
    for ch in range(2):
        early, late = band(rng.standard_normal(len(t)), 200, 5000), band(rng.standard_normal(len(t)), 200, 1800)
        ir = _edges((early * np.exp(-t / 0.12) + 0.8 * late * np.exp(-t / 0.38)) * (1 - np.exp(-t / 0.012)), 0.001, 0.2)
        ir = np.concatenate([np.zeros(round(0.018 * RATE)), ir / np.sqrt(np.sum(ir ** 2))])
        out[:, ch] = fft.irfft(fft.rfft(x[:, ch]) * fft.rfft(ir, N), N)
    return out


def synthesize(seed: int = 2026) -> np.ndarray:
    """The loop as ``int16`` samples, shape (:data:`N`, 2)."""
    rng = np.random.default_rng(seed)
    drums, low, horns = drums_track(rng), bass_track(rng), brass_track(rng)
    drums, low, horns = 0.8 * drums, 0.7 * low, 1.9 * horns   # horns up front: phones and laptops play little under 120 Hz
    dry = drums + low + horns
    wet = reverb(0.7 * band(drums, 120) + horns, rng)
    mix = band(dry + REVERB_MIX * wet / np.std(wet) * np.std(dry), 30, 14_000)
    mix = np.tanh(0.95 * mix / np.percentile(np.abs(mix), 99.5))             # glue: rounds the loudest hits
    return np.round(mix / np.abs(mix).max() * PEAK * 32767).astype(np.int16)


def main() -> None:
    p = argparse.ArgumentParser(description="Synthesize the looping background music of the exported replay video.")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()
    audio = synthesize(args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(args.out, RATE, audio)
    print(f"{args.out}: {len(audio) / RATE:.2f} s, {RATE} Hz, stereo, {args.out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
