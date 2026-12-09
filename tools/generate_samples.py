#!/usr/bin/env python3
"""
MeloWave Samples — banque de samples 100 % originaux, générés par synthèse
procédurale (aucun enregistrement, aucun sample tiers).

Usage : lancer depuis la racine du projet :
    python3 tools/generate_samples.py

Produit :
    Samples/*.wav          (44,1 kHz, 16 bits, normalisés à -1 dBFS)
    Samples/metadata.json
    Samples/LICENSE.txt    (CC0 / domaine public)
"""

import json
import os

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfilt

SR = 44100
PEAK = 10 ** (-1 / 20)  # -1 dBFS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAMPLES_DIR = os.path.join(ROOT, "Samples")

rng_global = np.random.default_rng(20261209)


# ---------------------------------------------------------------------------
# Utilitaires
# ---------------------------------------------------------------------------

def t_axis(dur):
    return np.arange(int(round(dur * SR))) / SR


def filt(x, cutoff, btype="low", order=4):
    nyq = SR / 2
    if isinstance(cutoff, (list, tuple)):
        wn = [c / nyq for c in cutoff]
    else:
        wn = cutoff / nyq
    sos = butter(order, wn, btype=btype, output="sos")
    return sosfilt(sos, x)


def noise(dur, seed):
    rng = np.random.default_rng(seed)
    return rng.standard_normal(int(round(dur * SR)))


def env_exp(dur, attack, decay):
    """Enveloppe : montée douce puis décroissance exponentielle."""
    t = t_axis(dur)
    return (1 - np.exp(-t / max(attack, 1e-4))) * np.exp(-t / decay)


def finalize(x, fade_ms=2.0, trim=True, fade_out_ms=None):
    """Nettoie les silences, applique des fondus anti-clic, normalise à -1 dBFS."""
    x = np.asarray(x, dtype=np.float64)
    if trim and len(x) > 0:
        peak = np.max(np.abs(x))
        if peak > 0:
            idx = np.where(np.abs(x) > peak * 10 ** (-50 / 20))[0]
            if len(idx):
                start = max(0, idx[0] - int(0.002 * SR))
                end = min(len(x), idx[-1] + int(0.005 * SR))
                x = x[start:end]
    n = len(x)
    fade = min(int(fade_ms / 1000 * SR), n // 2)
    if fade > 0:
        x[:fade] *= np.linspace(0, 1, fade)
    fade_out = min(int((fade_out_ms or fade_ms) / 1000 * SR), n // 2)
    if fade_out > 0:
        x[-fade_out:] *= np.linspace(1, 0, fade_out)
    peak = np.max(np.abs(x)) if n else 0
    if peak > 0:
        x = x / peak * PEAK
    return x


def midi_freq(m):
    return 440.0 * 2 ** ((m - 69) / 12)


# ---------------------------------------------------------------------------
# Synthèse des one-shots
# ---------------------------------------------------------------------------

def synth_kick(f0, f1, tau_p, tau_a, click, drive, seed):
    dur = max(0.3, tau_a * 5.5)
    t = t_axis(dur)
    freq = f1 + (f0 - f1) * np.exp(-t / tau_p)
    phase = 2 * np.pi * np.cumsum(freq) / SR
    body = np.sin(phase) * np.exp(-t / tau_a)
    body += 0.25 * np.sin(2 * phase) * np.exp(-t / (tau_a * 0.4))
    clk = filt(noise(dur, seed), 3000, "high") * np.exp(-t / 0.0025) * click
    y = np.tanh((body + clk) * drive) / np.tanh(drive)
    return finalize(y)


def synth_snare(body_freq, tone_amt, noise_decay, seed):
    dur = 0.35
    t = t_axis(dur)
    n = filt(noise(dur, seed), [1200, 6500], "band")
    n = n * env_exp(dur, 0.001, noise_decay)
    body = np.sin(2 * np.pi * body_freq * t) * np.exp(-t / 0.07) * tone_amt
    body += 0.4 * np.sin(2 * np.pi * body_freq * 1.9 * t) * np.exp(-t / 0.04) * tone_amt
    return finalize(n * 0.9 + body)


def synth_clap(seed, spread=0.011, tail_decay=0.16):
    dur = 0.45
    t = t_axis(dur)
    n = filt(noise(dur, seed), [900, 3200], "band")
    env = np.zeros_like(t)
    for i, off in enumerate([0.0, spread, spread * 2, spread * 3]):
        env += np.exp(-np.maximum(t - off, 0) / 0.008) * (t >= off) * (0.7 if i < 3 else 1.0)
    env += np.exp(-t / tail_decay) * 0.5
    return finalize(n * env)


def synth_hat(dur, decay, seed, bright=7500):
    t = t_axis(dur)
    n = filt(noise(dur, seed), bright, "high")
    metal = sum(
        np.sign(np.sin(2 * np.pi * f * t)) * 0.12
        for f in (8320, 10440, 12680, 14920)
    )
    metal = filt(metal, bright, "high")
    return finalize((n * 0.8 + metal) * env_exp(dur, 0.0008, decay))


def synth_shaker(seed):
    dur = 0.3
    t = t_axis(dur)
    n = filt(noise(dur, seed), [4500, 9000], "band")
    env = np.exp(-((t - 0.03) ** 2) / (2 * 0.03 ** 2)) + 0.7 * np.exp(
        -((t - 0.16) ** 2) / (2 * 0.035 ** 2)
    )
    return finalize(n * env)


def synth_tambourine(seed):
    dur = 0.5
    t = t_axis(dur)
    n = filt(noise(dur, seed), 7000, "high") * env_exp(dur, 0.001, 0.12)
    jingle = sum(
        np.sin(2 * np.pi * f * t) * np.exp(-t / 0.25) * 0.15
        for f in (6200, 8400, 10900, 13400)
    )
    return finalize(n + jingle)


def synth_conga(f_start, f_end, decay, seed):
    dur = 0.35
    t = t_axis(dur)
    freq = f_end + (f_start - f_end) * np.exp(-t / 0.03)
    phase = 2 * np.pi * np.cumsum(freq) / SR
    tone = np.sin(phase) * np.exp(-t / decay)
    tap = filt(noise(dur, seed), 2000, "high") * np.exp(-t / 0.004) * 0.4
    return finalize(tone + tap)


def synth_rim(seed):
    dur = 0.12
    t = t_axis(dur)
    n = filt(noise(dur, seed), [1400, 2600], "band") * np.exp(-t / 0.012)
    ping = np.sin(2 * np.pi * 830 * t) * np.exp(-t / 0.02) * 0.5
    return finalize(n + ping)


def synth_woodblock(freq=760):
    dur = 0.15
    t = t_axis(dur)
    y = np.sin(2 * np.pi * freq * t) * np.exp(-t / 0.03)
    y += 0.5 * np.sin(2 * np.pi * freq * 2.76 * t) * np.exp(-t / 0.012)
    return finalize(y)


def synth_clave(freq=2400):
    dur = 0.12
    t = t_axis(dur)
    y = np.sin(2 * np.pi * freq * t) * np.exp(-t / 0.018)
    y += 0.3 * np.sin(2 * np.pi * freq * 1.5 * t) * np.exp(-t / 0.008)
    return finalize(y)


def synth_bongo(f_start, f_end, seed):
    return synth_conga(f_start, f_end, 0.09, seed)


def synth_bass(freq, kind, dur=1.1, seed=0):
    t = t_axis(dur)
    env = env_exp(dur, 0.004, dur * 0.45)
    if kind == "sub":
        y = np.sin(2 * np.pi * freq * t) + 0.2 * np.sin(4 * np.pi * freq * t)
        y *= env
    elif kind == "saw":
        phase = (freq * t) % 1.0
        saw = 2 * phase - 1
        y = filt(saw, 700, "low") * env
        y = np.tanh(y * 1.6)
    elif kind == "square":
        phase = (freq * t) % 1.0
        sq = np.where(phase < 0.5, 1.0, -1.0)
        y = filt(sq, 900, "low") * env
    elif kind == "reese":
        y = np.zeros_like(t)
        for det in (-6, 0, 6):  # cents
            f = freq * 2 ** (det / 1200)
            y += 2 * ((f * t) % 1.0) - 1
        y = filt(y / 3, 500, "low") * env
        y = np.tanh(y * 1.4)
    elif kind == "pluck":
        phase = (freq * t) % 1.0
        saw = 2 * phase - 1
        y = filt(saw, 1600, "low") * env_exp(dur, 0.002, 0.18)
        y += 0.6 * np.sin(2 * np.pi * freq * t) * env_exp(dur, 0.002, 0.3)
    else:
        raise ValueError(kind)
    return finalize(y, fade_ms=3, fade_out_ms=40)


# ---------------------------------------------------------------------------
# Boucles mélodiques
# ---------------------------------------------------------------------------

CHORDS = {
    "min": [0, 3, 7, 12],
    "maj": [0, 4, 7, 12],
    "min7": [0, 3, 7, 10],
    "maj7": [0, 4, 7, 11],
}


def saw_wave(freq, dur, detune_cents=0):
    t = t_axis(dur)
    f = freq * 2 ** (detune_cents / 1200)
    return 2 * ((f * t) % 1.0) - 1


def pad_chord(root_midi, quality, dur):
    y = np.zeros(int(round(dur * SR)))
    for interval in CHORDS[quality]:
        f = midi_freq(root_midi + interval)
        for det in (-7, 7):
            y += saw_wave(f, dur, det) * 0.08
    y = filt(y, 1100, "low")
    t = t_axis(dur)
    env = np.minimum(1, t / 0.45) * np.minimum(1, np.maximum(dur - t, 0) / 0.35)
    return y * env


def pluck_note(midi, dur, decay=0.2):
    f = midi_freq(midi)
    t = t_axis(dur)
    tri = 2 * np.abs(2 * ((f * t) % 1.0) - 1) - 1
    y = filt(tri, 2600, "low") + 0.4 * filt(saw_wave(f, dur), 1800, "low")
    return y * env_exp(dur, 0.003, decay)


def add_circular(buf, hit, start):
    n = len(buf)
    idx = (start + np.arange(len(hit))) % n
    buf[idx] += hit


def circular_delay(x, delay_s, feedback=0.32, mix=0.3, taps=3):
    d = int(round(delay_s * SR))
    y = x.copy()
    for k in range(1, taps + 1):
        y += mix * feedback ** (k - 1) * np.roll(x, d * k)
    return y


def synth_melodic_loop(bpm, progression, bars=4, style="arp", seed=0):
    """progression : liste de (racine_midi, qualité) par mesure."""
    beat = 60 / bpm
    bar = beat * 4
    total = bar * bars
    n = int(round(total * SR))
    buf = np.zeros(n)
    rng = np.random.default_rng(seed)

    for b in range(bars):
        root, quality = progression[b % len(progression)]
        bar_start = int(round(b * bar * SR))
        if style in ("pad", "padarp"):
            pad = pad_chord(root, quality, bar)
            add_circular(buf, pad * 0.8, bar_start)
        if style in ("arp", "padarp", "pluck"):
            steps = 16 if style == "arp" else 8
            step_dur = bar / steps
            tones = [root + 12 + iv for iv in CHORDS[quality]] + [root + 24]
            pattern = [0, 2, 1, 3, 2, 4, 3, 1]
            for s in range(steps):
                if style == "pluck" and rng.random() < 0.25:
                    continue
                midi = tones[pattern[s % len(pattern)] % len(tones)]
                note = pluck_note(midi, step_dur * 2.2, decay=0.16 if style == "arp" else 0.24)
                add_circular(buf, note * 0.5, bar_start + int(round(s * step_dur * SR)))
        if style == "pluck":
            # ligne de basse douce sur les temps
            for beat_i in range(4):
                f = midi_freq(root - 12)
                t = t_axis(beat * 0.9)
                bass = np.sin(2 * np.pi * f * t) * env_exp(beat * 0.9, 0.005, 0.22)
                add_circular(buf, bass * 0.45, bar_start + int(round(beat_i * beat * SR)))

    buf = circular_delay(buf, beat * 0.75, feedback=0.35, mix=0.28)
    # Contenu déjà circulaire (notes et délai bouclent) : aucun fondu,
    # sinon on créerait un creux audible à la jonction.
    return finalize(buf, fade_ms=0, trim=False)


# ---------------------------------------------------------------------------
# Boucles de batterie
# ---------------------------------------------------------------------------

def synth_drum_loop(bpm, pattern, bars=2, seed=0):
    beat = 60 / bpm
    bar = beat * 4
    total = bar * bars
    n = int(round(total * SR))
    buf = np.zeros(n)
    step = bar / 16

    kick = synth_kick(150, 48, 0.045, 0.16, 0.5, 1.3, seed + 1)
    kick_soft = synth_kick(130, 55, 0.06, 0.22, 0.25, 1.0, seed + 2)
    hat_c = synth_hat(0.12, 0.03, seed + 3)
    hat_o = synth_hat(0.5, 0.22, seed + 4)
    clap = synth_clap(seed + 5)
    shaker = synth_shaker(seed + 6)
    conga = synth_conga(420, 260, 0.12, seed + 7)
    rim = synth_rim(seed + 8)

    hits = {
        "K": (kick, 1.0), "k": (kick_soft, 0.85),
        "H": (hat_c, 0.5), "h": (hat_c, 0.28), "O": (hat_o, 0.45),
        "C": (clap, 0.7), "S": (shaker, 0.4), "G": (conga, 0.55), "R": (rim, 0.5),
    }
    for b in range(bars):
        for s in range(16):
            pos = int(round((b * bar + s * step) * SR))
            for layer in pattern.values():
                ch = layer[s]
                if ch in hits:
                    hit, gain = hits[ch]
                    add_circular(buf, hit * gain, pos)
    # Hits ajoutés circulairement : la boucle est continue sans fondu.
    return finalize(buf, fade_ms=0, trim=False)


# ---------------------------------------------------------------------------
# FX
# ---------------------------------------------------------------------------

def sweep_filter(x, f_start, f_end, btype="band", chunk=2048):
    """Filtre dont la fréquence glisse de f_start à f_end."""
    y = np.zeros_like(x)
    n_chunks = int(np.ceil(len(x) / chunk))
    for i in range(n_chunks):
        seg = x[i * chunk:(i + 1) * chunk]
        frac = i / max(n_chunks - 1, 1)
        fc = f_start * (f_end / f_start) ** frac
        if btype == "band":
            wn = [max(fc * 0.7, 40) / (SR / 2), min(fc * 1.4, 19000) / (SR / 2)]
        else:
            wn = fc / (SR / 2)
        sos = butter(2, wn, btype=btype, output="sos")
        y[i * chunk:(i + 1) * chunk] = sosfilt(sos, seg)
    return y


def synth_fx(kind, seed):
    if kind == "riser_noise":
        dur = 3.0
        t = t_axis(dur)
        y = sweep_filter(noise(dur, seed), 300, 9000)
        y *= (t / dur) ** 1.6
        return finalize(y, fade_ms=5)
    if kind == "riser_tonal":
        dur = 2.5
        t = t_axis(dur)
        freq = 110 * 2 ** (2 * t / dur)
        phase = 2 * np.pi * np.cumsum(freq) / SR
        y = (np.sin(phase) + 0.3 * np.sin(2 * phase)) * (t / dur) ** 1.3
        y += sweep_filter(noise(dur, seed), 500, 7000) * 0.3 * (t / dur)
        return finalize(y, fade_ms=5)
    if kind == "downlifter":
        dur = 2.5
        t = t_axis(dur)
        y = sweep_filter(noise(dur, seed), 9000, 250)
        y *= (1 - t / dur) ** 1.2
        freq = 660 * 2 ** (-2 * t / dur)
        phase = 2 * np.pi * np.cumsum(freq) / SR
        y += 0.4 * np.sin(phase) * (1 - t / dur)
        return finalize(y, fade_ms=5)
    if kind == "impact":
        dur = 1.6
        t = t_axis(dur)
        freq = 30 + 110 * np.exp(-t / 0.18)
        phase = 2 * np.pi * np.cumsum(freq) / SR
        y = np.sin(phase) * np.exp(-t / 0.55)
        y += filt(noise(dur, seed), 900, "low") * np.exp(-t / 0.12) * 0.8
        return finalize(y)
    if kind == "sub_drop":
        dur = 1.8
        t = t_axis(dur)
        freq = 28 + 70 * np.exp(-t / 0.5)
        phase = 2 * np.pi * np.cumsum(freq) / SR
        y = np.sin(phase) * env_exp(dur, 0.01, 0.7)
        return finalize(y)
    if kind == "reverse_crash":
        dur = 2.0
        t = t_axis(dur)
        n = filt(noise(dur, seed), 6500, "high")
        y = n * (t / dur) ** 2.2
        y[int(-0.002 * SR):] *= np.linspace(1, 0, int(0.002 * SR))
        return finalize(y, fade_ms=1)
    if kind == "sweep_up_short":
        dur = 1.0
        t = t_axis(dur)
        y = sweep_filter(noise(dur, seed), 400, 12000)
        y *= np.sin(np.pi * t / dur) ** 0.7
        return finalize(y, fade_ms=5)
    if kind == "noise_fall":
        dur = 1.5
        t = t_axis(dur)
        y = sweep_filter(noise(dur, seed), 6000, 300, btype="low")
        y *= np.exp(-t / 0.6)
        return finalize(y, fade_ms=5)
    raise ValueError(kind)


# ---------------------------------------------------------------------------
# Catalogue
# ---------------------------------------------------------------------------

def build_catalog():
    """Retourne une liste de dicts : file, name, category, bpm, key, tags, audio."""
    items = []

    def add(file, name, category, bpm, key, tags, audio):
        items.append(dict(file=file, name=name, category=category,
                          bpm=bpm, key=key, tags=tags, audio=audio))

    # --- Kicks -------------------------------------------------------------
    kicks = [
        ("Kick_Deep_01", "Deep Kick 01", 160, 42, 0.05, 0.17, 0.4, 1.2, ["deep", "sub", "edm"]),
        ("Kick_Deep_02", "Deep Kick 02", 140, 40, 0.07, 0.21, 0.3, 1.1, ["deep", "long", "house"]),
        ("Kick_Punchy_01", "Punchy Kick 01", 180, 55, 0.03, 0.09, 0.8, 1.5, ["punchy", "edm", "festival"]),
        ("Kick_Punchy_02", "Punchy Kick 02", 200, 60, 0.025, 0.07, 0.9, 1.7, ["punchy", "short", "edm"]),
        ("Kick_Techno_01", "Techno Kick 01", 150, 48, 0.04, 0.12, 0.6, 1.8, ["techno", "driving", "rumble"]),
        ("Kick_Techno_02", "Techno Kick 02", 170, 50, 0.035, 0.1, 0.7, 2.0, ["techno", "hard", "driving"]),
        ("Kick_Afro_01", "Afro Kick 01", 130, 52, 0.06, 0.15, 0.35, 1.0, ["afro-house", "warm", "round"]),
        ("Kick_Afro_02", "Afro Kick 02", 120, 58, 0.08, 0.16, 0.25, 0.9, ["afro-house", "soft", "groove"]),
        ("Kick_House_01", "House Kick 01", 155, 50, 0.045, 0.13, 0.5, 1.3, ["house", "classic"]),
        ("Kick_Sub_01", "Sub Kick 01", 110, 38, 0.09, 0.24, 0.2, 1.0, ["sub", "deep", "melodic-techno"]),
    ]
    for i, (fn, name, f0, f1, tp, ta, clk, drv, tags) in enumerate(kicks):
        add(f"{fn}.wav", name, "Kick", None, None, tags,
            synth_kick(f0, f1, tp, ta, clk, drv, 100 + i))

    # --- Snares & claps ----------------------------------------------------
    snares = [
        ("Snare_Classic_01", "Classic Snare 01", 190, 0.8, 0.09),
        ("Snare_Classic_02", "Classic Snare 02", 210, 0.7, 0.07),
        ("Snare_Tight_01", "Tight Snare 01", 240, 0.6, 0.045),
        ("Snare_Bright_01", "Bright Snare 01", 200, 0.5, 0.11),
        ("Snare_Deep_01", "Deep Snare 01", 165, 0.95, 0.1),
    ]
    for i, (fn, name, bf, ta, nd) in enumerate(snares):
        add(f"{fn}.wav", name, "Snare", None, None, ["snare", "edm", "house"],
            synth_snare(bf, ta, nd, 200 + i))

    claps = [
        ("Clap_Classic_01", "Classic Clap 01", 0.011, 0.16),
        ("Clap_Classic_02", "Classic Clap 02", 0.009, 0.12),
        ("Clap_Wide_01", "Wide Clap 01", 0.016, 0.22),
        ("Clap_Tight_01", "Tight Clap 01", 0.007, 0.09),
        ("Clap_Afro_01", "Afro Clap 01", 0.013, 0.19),
    ]
    for i, (fn, name, sp, td) in enumerate(claps):
        add(f"{fn}.wav", name, "Clap", None, None, ["clap", "house", "afro-house"],
            synth_clap(250 + i, sp, td))

    # --- Hats --------------------------------------------------------------
    hats = [
        ("Hat_Closed_01", "Closed Hat 01", 0.12, 0.03, 7500, ["closed", "hat"]),
        ("Hat_Closed_02", "Closed Hat 02", 0.1, 0.02, 8500, ["closed", "hat", "tight"]),
        ("Hat_Closed_03", "Closed Hat 03", 0.15, 0.045, 6800, ["closed", "hat", "warm"]),
        ("Hat_Closed_04", "Closed Hat 04", 0.12, 0.025, 9000, ["closed", "hat", "bright"]),
        ("Hat_Open_01", "Open Hat 01", 0.55, 0.24, 7200, ["open", "hat"]),
        ("Hat_Open_02", "Open Hat 02", 0.7, 0.34, 6800, ["open", "hat", "long"]),
        ("Hat_Open_03", "Open Hat 03", 0.45, 0.18, 8200, ["open", "hat", "bright"]),
        ("Hat_Pedal_01", "Pedal Hat 01", 0.2, 0.07, 7800, ["pedal", "hat", "groove"]),
    ]
    for i, (fn, name, dur, dec, br, tags) in enumerate(hats):
        add(f"{fn}.wav", name, "Hat", None, None, tags,
            synth_hat(dur, dec, 300 + i, br))

    # --- Percussions -------------------------------------------------------
    percs = [
        ("Perc_Shaker_01", "Shaker 01", lambda: synth_shaker(401), ["shaker", "afro-house"]),
        ("Perc_Shaker_02", "Shaker 02", lambda: synth_shaker(402), ["shaker", "groove"]),
        ("Perc_Tambourine_01", "Tambourine 01", lambda: synth_tambourine(403), ["tambourine", "house"]),
        ("Perc_Conga_Hi_01", "Conga Hi 01", lambda: synth_conga(460, 300, 0.11, 404), ["conga", "afro"]),
        ("Perc_Conga_Lo_01", "Conga Lo 01", lambda: synth_conga(320, 200, 0.15, 405), ["conga", "afro"]),
        ("Perc_Bongo_01", "Bongo 01", lambda: synth_bongo(520, 360, 406), ["bongo", "afro"]),
        ("Perc_Rim_01", "Rim 01", lambda: synth_rim(407), ["rim", "percussion"]),
        ("Perc_Woodblock_01", "Woodblock 01", lambda: synth_woodblock(760), ["woodblock", "percussion"]),
        ("Perc_Clave_01", "Clave 01", lambda: synth_clave(2400), ["clave", "afro"]),
    ]
    for fn, name, fn_audio, tags in percs:
        add(f"{fn}.wav", name, "Percussion", None, None, tags, fn_audio())

    # --- Basses ------------------------------------------------------------
    basses = [
        ("Bass_Sub_A1", "Sub Bass A1", 55.00, "sub", "A", ["sub", "deep"]),
        ("Bass_Sub_C2", "Sub Bass C2", 65.41, "sub", "C", ["sub", "deep"]),
        ("Bass_Sub_F1", "Sub Bass F1", 43.65, "sub", "F", ["sub", "deep"]),
        ("Bass_Sub_G1", "Sub Bass G1", 49.00, "sub", "G", ["sub", "deep"]),
        ("Bass_Saw_A1", "Saw Bass A1", 55.00, "saw", "A", ["saw", "edm"]),
        ("Bass_Saw_C2", "Saw Bass C2", 65.41, "saw", "C", ["saw", "edm"]),
        ("Bass_Square_F2", "Square Bass F2", 87.31, "square", "F", ["square", "house"]),
        ("Bass_Reese_G1", "Reese Bass G1", 49.00, "reese", "G", ["reese", "techno"]),
        ("Bass_Pluck_D2", "Pluck Bass D2", 73.42, "pluck", "D", ["pluck", "melodic"]),
        ("Bass_Saw_Eb2", "Saw Bass Eb2", 77.78, "saw", "Eb", ["saw", "melodic-techno"]),
    ]
    for i, (fn, name, freq, kind, key, tags) in enumerate(basses):
        add(f"{fn}.wav", name, "Bass", None, key, tags,
            synth_bass(freq, kind, seed=500 + i))

    # --- Boucles mélodiques -------------------------------------------------
    # Racines MIDI : A2=45, C3=48, D3=50, Eb3=51, E3=52, F3=53, G3=55
    loops = [
        ("Loop_Melodic_124BPM_Am_01", "Melodic Loop Am 124", 124, "Am",
         [(45, "min"), (41, "maj"), (48, "maj"), (43, "maj")], 4, "arp",
         ["melodic-techno", "arp", "emotional"]),
        ("Loop_Melodic_122BPM_Cm_01", "Melodic Loop Cm 122", 122, "Cm",
         [(48, "min"), (44, "maj"), (51, "maj"), (46, "maj")], 4, "padarp",
         ["melodic-techno", "pad", "arp"]),
        ("Loop_Melodic_120BPM_Fm_01", "Melodic Loop Fm 120", 120, "Fm",
         [(53, "min"), (49, "maj"), (44, "maj"), (51, "maj")], 4, "padarp",
         ["afro-house", "pad", "deep"]),
        ("Loop_Melodic_126BPM_Gm_01", "Melodic Loop Gm 126", 126, "Gm",
         [(55, "min"), (51, "maj"), (46, "maj"), (53, "maj")], 4, "arp",
         ["melodic-techno", "arp", "driving"]),
        ("Loop_Melodic_123BPM_Dm_01", "Melodic Loop Dm 123", 123, "Dm",
         [(50, "min"), (46, "maj"), (53, "maj"), (48, "maj")], 2, "pad",
         ["melodic-techno", "pad", "atmospheric"]),
        ("Loop_Melodic_125BPM_Em_01", "Melodic Loop Em 125", 125, "Em",
         [(52, "min"), (48, "maj"), (55, "maj"), (50, "maj")], 4, "arp",
         ["melodic-techno", "arp", "uplifting"]),
        ("Loop_Melodic_121BPM_Am_02", "Afro Pluck Loop Am 121", 121, "Am",
         [(45, "min7"), (45, "min7"), (41, "maj7"), (43, "maj")], 4, "pluck",
         ["afro-house", "pluck", "groove"]),
        ("Loop_Melodic_127BPM_Cm_02", "Melodic Loop Cm 127", 127, "Cm",
         [(48, "min"), (48, "min"), (44, "maj"), (46, "maj")], 4, "arp",
         ["melodic-techno", "arp", "dark"]),
        ("Loop_Melodic_120BPM_Gm_02", "Afro Pluck Loop Gm 120", 120, "Gm",
         [(55, "min7"), (51, "maj7"), (46, "maj"), (53, "maj")], 2, "pluck",
         ["afro-house", "pluck", "warm"]),
        ("Loop_Melodic_128BPM_Dm_02", "Melodic Loop Dm 128", 128, "Dm",
         [(50, "min"), (46, "maj"), (48, "maj"), (50, "min")], 4, "padarp",
         ["melodic-techno", "pad", "arp", "peak-time"]),
    ]
    for i, (fn, name, bpm, key, prog, bars, style, tags) in enumerate(loops):
        add(f"{fn}.wav", name, "Melodic Loop", bpm, key, tags,
            synth_melodic_loop(bpm, prog, bars, style, seed=600 + i))

    # --- Boucles de batterie -----------------------------------------------
    drum_loops = [
        ("Loop_Drums_124BPM_01", "Techno Drums 124", 124, 4,
         {"kick": "K...K...K...K...", "hat": "..H...H...H...H.", "clap": "....C.......C...",
          "shaker": "h.h.h.h.h.h.h.h."},
         ["techno", "four-on-the-floor"]),
        ("Loop_Drums_122BPM_01", "Afro Drums 122", 122, 4,
         {"kick": "K..k..K...k.K...", "hat": "..h...H...h...H.", "perc": "..G...R...G...R.",
          "shaker": "S.S.S.S.S.S.S.S."},
         ["afro-house", "groove", "percussion"]),
        ("Loop_Drums_120BPM_01", "Deep House Drums 120", 120, 2,
         {"kick": "K...K...K...K...", "hat": "..O...H...O...H.", "clap": "....C.......C..."},
         ["deep-house", "groove"]),
        ("Loop_Drums_126BPM_01", "Driving Techno Drums 126", 126, 4,
         {"kick": "K...K...K...K...", "hat": "H.H.H.H.H.H.H.H.", "open": "..O...O...O...O.",
          "clap": "....C.......C..."},
         ["techno", "driving", "peak-time"]),
        ("Loop_Drums_121BPM_01", "Afro Groove Drums 121", 121, 4,
         {"kick": "K.....K...k.....", "hat": "..h..h..h..h..h.", "perc": "....G..R....G..R",
          "shaker": "S.S.S.S.S.S.S.S."},
         ["afro-house", "groove", "syncopated"]),
        ("Loop_Drums_125BPM_01", "Melodic Techno Drums 125", 125, 4,
         {"kick": "K...K...K...K...", "hat": "..H...H...H...H.", "clap": "....C.......C...",
          "perc": "......R.......R."},
         ["melodic-techno", "groove"]),
        ("Loop_Drums_123BPM_01", "House Drums 123", 123, 2,
         {"kick": "K...K...K...K...", "hat": "..H...H...H...H.", "clap": "....C.......C...",
          "shaker": "..S...S...S...S."},
         ["house", "classic"]),
        ("Loop_Drums_128BPM_01", "Peak Techno Drums 128", 128, 4,
         {"kick": "K...K...K...K...", "hat": "H.H.H.H.H.H.H.H.", "open": "....O.......O...",
          "clap": "....C.......C...", "perc": "..R...R...R...R."},
         ["techno", "peak-time", "driving"]),
    ]
    for i, (fn, name, bpm, bars, pattern, tags) in enumerate(drum_loops):
        add(f"{fn}.wav", name, "Drum Loop", bpm, None, tags,
            synth_drum_loop(bpm, pattern, bars, seed=700 + i))

    # --- FX ------------------------------------------------------------------
    fxs = [
        ("FX_Riser_Noise_01", "Noise Riser 01", "riser_noise", ["riser", "build-up", "transition"]),
        ("FX_Riser_Tonal_01", "Tonal Riser 01", "riser_tonal", ["riser", "build-up", "tonal"]),
        ("FX_Downlifter_01", "Downlifter 01", "downlifter", ["downlifter", "transition"]),
        ("FX_Impact_01", "Impact 01", "impact", ["impact", "drop", "hit"]),
        ("FX_SubDrop_01", "Sub Drop 01", "sub_drop", ["sub", "drop", "impact"]),
        ("FX_ReverseCrash_01", "Reverse Crash 01", "reverse_crash", ["reverse", "crash", "build-up"]),
        ("FX_SweepUp_01", "Sweep Up 01", "sweep_up_short", ["sweep", "transition"]),
        ("FX_NoiseFall_01", "Noise Fall 01", "noise_fall", ["fall", "transition", "downlifter"]),
    ]
    for i, (fn, name, kind, tags) in enumerate(fxs):
        add(f"{fn}.wav", name, "FX", None, None, tags, synth_fx(kind, 800 + i))

    return items


LICENSE_TEXT = """MeloWave Samples — Licence
============================

Tous les samples contenus dans ce dossier sont des créations originales
générées par synthèse procédurale (scripts tools/generate_samples.py et
tools/generate_pack.py). Aucun enregistrement existant et aucun sample
tiers n'ont été utilisés ; les voix sont synthétisées par formants.

Ces samples sont placés sous licence CC0 1.0 (domaine public) :
https://creativecommons.org/publicdomain/zero/1.0/

Vous pouvez les utiliser librement, y compris à des fins commerciales,
les modifier et les redistribuer, sans attribution obligatoire.
"""


def main():
    os.makedirs(SAMPLES_DIR, exist_ok=True)
    items = build_catalog()
    metadata = []
    for it in items:
        audio = it.pop("audio")
        path = os.path.join(SAMPLES_DIR, it["file"])
        pcm = np.clip(audio, -1, 1)
        wavfile.write(path, SR, (pcm * 32767).astype(np.int16))
        it["duration"] = round(len(audio) / SR, 2)
        metadata.append(it)
        print(f"{it['file']:42s} {it['category']:14s} {it['duration']:6.2f}s")

    with open(os.path.join(SAMPLES_DIR, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    with open(os.path.join(SAMPLES_DIR, "LICENSE.txt"), "w", encoding="utf-8") as f:
        f.write(LICENSE_TEXT)

    print(f"\n{len(metadata)} samples générés dans {SAMPLES_DIR}")


if __name__ == "__main__":
    main()
