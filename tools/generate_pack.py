#!/usr/bin/env python3
"""
MeloWave Samples — générateur de packs de samples procéduraux (CC0).

Génère une banque étendue de 40 000 samples 100 % synthétisés (aucun
enregistrement, aucun sample tiers), découpée en packs téléchargeables
(< 2 Go chacun, limite des fichiers de release GitHub).

Chaque sample est déterministe : sa graine dérive de
(seed_base, catégorie, index), donc la génération est reproductible et
parallélisable sans changer le résultat.

Exemples :
    python3 tools/generate_pack.py --plan
    python3 tools/generate_pack.py --pack 01_Drums_Essentials --out packs/
    python3 tools/generate_pack.py --all --out packs/ --jobs 8
    python3 tools/generate_pack.py --pilot 1200 --out /tmp/melowave-pilot

Sortie par pack :
    <out>/<Pack>/<Catégorie>/*.wav   (44,1 kHz, 16 bits, -1 dBFS)
    <out>/<Pack>/metadata.json       (file, name, category, bpm, key, tags, duration)
    <out>/<Pack>/LICENSE.txt         (CC0)
"""

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfilt, lfilter

SR = 44100
PEAK = 10 ** (-1 / 20)  # -1 dBFS
DEFAULT_SEED = 20261210

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# Catégories : nom (affiché dans le plugin) -> (cible, dossier, id stable)
# Somme des cibles : 40 000 exactement.
CATEGORIES = {
    "Kick":         (3500, "Kicks", 1),
    "Snare":        (2000, "Snares", 2),
    "Clap":         (1500, "Claps", 3),
    "Hat":          (2500, "Hats", 4),
    "Percussion":   (3000, "Percussion", 5),
    "Tom":          (800,  "Toms", 6),
    "Bass":         (4500, "Bass", 7),
    "Bass Loop":    (1000, "BassLoops", 8),
    "Lead":         (4500, "Leads", 9),
    "Lead Note":    (2000, "LeadNotes", 10),
    "Arp & Keys":   (2000, "ArpsKeys", 11),
    "Pluck":        (1500, "Plucks", 12),
    "Voice Chop":   (2000, "VoiceChops", 13),
    "Voice Phrase": (1500, "VoicePhrases", 14),
    "Choir Pad":    (500,  "ChoirPads", 15),
    "Pad & Chords": (1200, "PadsChords", 16),
    "FX":           (3000, "FX", 17),
    "Melodic Loop": (1500, "MelodicLoops", 18),
    "Drum Loop":    (1500, "DrumLoops", 19),
}

# Packs : nom -> liste de (catégorie, index de départ, nombre ou None=toute la fin)
PACKS = {
    "01_Drums_Essentials": [
        ("Kick", 0, None), ("Snare", 0, None), ("Clap", 0, None),
        ("Hat", 0, None), ("Percussion", 0, None), ("Tom", 0, None),
    ],
    "02_Bass": [("Bass", 0, None), ("Bass Loop", 0, None)],
    "03_Leads_Vol1": [("Lead", 0, 2250)],
    "04_Leads_Vol2": [("Lead", 2250, None), ("Lead Note", 0, None)],
    "05_Arps_Keys_Plucks": [("Arp & Keys", 0, None), ("Pluck", 0, None)],
    "06_Voices": [("Voice Chop", 0, None), ("Voice Phrase", 0, None),
                  ("Choir Pad", 0, None)],
    "07_Pads_Melodic_Loops": [("Pad & Chords", 0, None), ("Melodic Loop", 0, None)],
    "08_FX_Drum_Loops": [("FX", 0, None), ("Drum Loop", 0, None)],
}

TOTAL_TARGET = sum(c[0] for c in CATEGORIES.values())
assert TOTAL_TARGET == 40000, TOTAL_TARGET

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

# ---------------------------------------------------------------------------
# Théorie musicale
# ---------------------------------------------------------------------------

SCALES = {
    "minor": [0, 2, 3, 5, 7, 8, 10],
    "major": [0, 2, 4, 5, 7, 9, 11],
    "dorian": [0, 2, 3, 5, 7, 9, 10],
    "phrygian": [0, 1, 3, 5, 7, 8, 10],
    "harmonic_minor": [0, 2, 3, 5, 7, 8, 11],
    "minor_pent": [0, 3, 5, 7, 10],
    "major_pent": [0, 2, 4, 7, 9],
}

CHORDS = {
    "min": [0, 3, 7], "maj": [0, 4, 7], "min7": [0, 3, 7, 10],
    "maj7": [0, 4, 7, 11], "dom7": [0, 4, 7, 10], "dim": [0, 3, 6],
    "sus4": [0, 5, 7], "add9": [0, 4, 7, 14], "min9": [0, 3, 7, 14],
}

# Progressions : (décalage en demi-tons depuis la tonique, qualité)
PROGRESSIONS_MINOR = [
    [(0, "min"), (8, "maj"), (3, "maj"), (10, "maj")],   # i VI III VII
    [(0, "min"), (5, "min"), (10, "maj"), (3, "maj")],   # i iv VII III
    [(0, "min"), (10, "maj"), (8, "maj"), (10, "maj")],  # i VII VI VII
    [(0, "min"), (5, "min"), (0, "min"), (7, "maj")],    # i iv i V
    [(0, "min"), (3, "maj"), (10, "maj"), (5, "min")],   # i III VII iv
    [(0, "min"), (10, "maj"), (8, "maj"), (7, "maj")],   # andalouse
    [(0, "min7"), (0, "min7"), (8, "maj7"), (10, "maj")],
    [(0, "min"), (8, "maj"), (10, "maj"), (0, "min")],
]
PROGRESSIONS_MAJOR = [
    [(0, "maj"), (7, "maj"), (9, "min"), (5, "maj")],    # I V vi IV
    [(0, "maj"), (9, "min"), (5, "maj"), (7, "maj")],    # I vi IV V
    [(9, "min"), (5, "maj"), (0, "maj"), (7, "maj")],    # vi IV I V
    [(0, "maj"), (5, "maj"), (7, "maj"), (5, "maj")],    # I IV V IV
    [(2, "min"), (7, "dom7"), (0, "maj"), (5, "maj")],   # ii V I IV
    [(0, "maj7"), (9, "min7"), (2, "min7"), (7, "dom7")],
]

MOODS = ["dark", "bright", "warm", "deep", "driving", "emotional",
         "uplifting", "groovy", "atmospheric", "peak-time", "melodic", "raw"]


def midi_freq(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def note_name(midi):
    return f"{NOTE_NAMES[midi % 12]}{midi // 12 - 1}"


def key_name(tonic_pc, minor):
    return NOTE_NAMES[tonic_pc % 12] + ("m" if minor else "")


def pick_key(rng, minor_prob=0.72):
    tonic = int(rng.integers(0, 12))
    minor = bool(rng.random() < minor_prob)
    return tonic, minor


def pick_progression(rng, minor):
    progs = PROGRESSIONS_MINOR if minor else PROGRESSIONS_MAJOR
    prog = list(progs[int(rng.integers(0, len(progs)))])
    # Variation occasionnelle : 7e/9e sur certains accords
    out = []
    for off, q in prog:
        if rng.random() < 0.18:
            q = {"min": "min7", "maj": "maj7"}.get(q, q)
        out.append((off, q))
    return out


def chord_tones(root_midi, quality, octave_up=0):
    return [root_midi + iv + 12 * octave_up for iv in CHORDS[quality]]


def scale_notes(tonic_midi, scale_name, lo, hi):
    scale = SCALES[scale_name]
    return [m for m in range(lo, hi + 1) if (m - tonic_midi) % 12 in scale]


# ---------------------------------------------------------------------------
# Utilitaires audio
# ---------------------------------------------------------------------------

def t_axis(dur):
    return np.arange(int(round(dur * SR))) / SR


def filt(x, cutoff, btype="low", order=4):
    nyq = SR / 2
    if isinstance(cutoff, (list, tuple)):
        wn = [min(max(c / nyq, 0.001), 0.999) for c in cutoff]
    else:
        wn = min(max(cutoff / nyq, 0.001), 0.999)
    sos = butter(order, wn, btype=btype, output="sos")
    return sosfilt(sos, x)


def filt_circular(x, cutoff, btype="low", order=4):
    """Filtre sans rupture de boucle : contexte circulaire des deux côtés."""
    pad = min(16384, len(x))
    xp = np.concatenate([x[-pad:], x, x[:pad]])
    y = filt(xp, cutoff, btype, order)
    return y[pad:pad + len(x)]


def filt_sweep(x, cutoffs, chunk=2048, order=2):
    """Passe-bas dont la coupure suit cutoffs (array de même longueur que x)."""
    y = np.zeros_like(x)
    nyq = SR / 2
    for i in range(0, len(x), chunk):
        seg = x[i:i + chunk]
        fc = float(np.clip(cutoffs[i], 60, 18000))
        sos = butter(order, fc / nyq, btype="low", output="sos")
        y[i:i + chunk] = sosfilt(sos, seg)
    return y


def noise_arr(n, rng):
    return rng.standard_normal(n)


def env_adsr(n, attack, decay, sustain, release):
    """Enveloppe ADSR sur n échantillons (temps en secondes)."""
    t = np.arange(n) / SR
    dur = n / SR
    env = np.ones(n)
    a = max(attack, 0.001)
    env = np.minimum(env, t / a)
    dec = np.exp(-np.maximum(t - a, 0) / max(decay, 0.005))
    env = env * (sustain + (1 - sustain) * dec)
    rel_start = max(dur - release, 0)
    env = env * np.where(t > rel_start,
                         np.maximum(1 - (t - rel_start) / max(release, 0.005), 0), 1.0)
    return env


def env_exp(dur, attack, decay):
    t = t_axis(dur)
    return (1 - np.exp(-t / max(attack, 1e-4))) * np.exp(-t / decay)


def finalize(x, fade_ms=2.0, trim=True, fade_out_ms=None):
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


def finalize_loop(x):
    """Boucle déjà circulaire : normalisation seule, aucun fondu."""
    return finalize(x, fade_ms=0, trim=False)


def add_circular(buf, hit, start):
    n = len(buf)
    idx = (start + np.arange(len(hit))) % n
    buf[idx] += hit


def circular_delay(x, delay_s, feedback=0.32, mix=0.26, taps=3):
    d = int(round(delay_s * SR))
    y = x.copy()
    for k in range(1, taps + 1):
        y += mix * feedback ** (k - 1) * np.roll(x, d * k)
    return y


def reverb(x, rng, mix=0.2, decay_s=1.4, circular=False):
    """Réverbération diffuse par convolution FFT avec une IR de bruit amorti."""
    n = len(x)
    ir_len = min(int(decay_s * SR), n if circular else int(decay_s * SR))
    t = np.arange(ir_len) / SR
    ir = rng.standard_normal(ir_len) * np.exp(-t / (decay_s * 0.35))
    ir = lfilter([0.35], [1, -0.65], ir)  # assombrit la queue
    ir /= (np.max(np.abs(ir)) + 1e-9)
    if circular:
        size = n
        wet = np.fft.irfft(np.fft.rfft(x) * np.fft.rfft(ir, size), size)
    else:
        size = n + ir_len
        wet = np.fft.irfft(np.fft.rfft(x, size) * np.fft.rfft(ir, size), size)[:n]
    wet /= (np.max(np.abs(wet)) + 1e-9)
    return x * (1 - mix) + wet * mix * (np.max(np.abs(x)) + 1e-9)


def soft_clip(x, drive=1.5):
    return np.tanh(x * drive) / np.tanh(drive)


# ---------------------------------------------------------------------------
# Rendu de timbres (oscillateurs à phase, harmoniques additives)
# ---------------------------------------------------------------------------

def render_tone(freq, timbre, rng, fm_ratio=2.0, fm_index=3.0):
    """freq : array de fréquences instantanées. Retourne l'onde brute."""
    phase = np.cumsum(freq) / SR  # en cycles
    fmax = float(np.max(freq)) if len(freq) else 440.0
    if timbre == "sine":
        y = np.sin(2 * np.pi * phase) + 0.18 * np.sin(4 * np.pi * phase)
        return y / 1.18
    if timbre == "triangle":
        y = np.zeros_like(phase)
        k = 1
        while k * fmax < 16000 and k <= 15:
            y += ((-1) ** ((k - 1) // 2)) * np.sin(2 * np.pi * k * phase) / (k * k)
            k += 2
        return y * 1.1
    if timbre == "saw":
        y = np.zeros_like(phase)
        k = 1
        while k * fmax < 17000 and k <= 28:
            y += np.sin(2 * np.pi * k * phase) / k
            k += 1
        return y * 0.62
    if timbre == "square":
        y = np.zeros_like(phase)
        k = 1
        while k * fmax < 16000 and k <= 21:
            y += np.sin(2 * np.pi * k * phase) / k
            k += 2
        return y * 0.8
    if timbre == "pulse":
        frac = phase % 1.0
        return np.where(frac < 0.3, 0.8, -0.35)
    if timbre == "supersaw":
        y = np.zeros_like(phase)
        for det in (-18, -11, -5, 0, 5, 11, 18):
            y += 2 * ((phase * 2 ** (det / 1200)) % 1.0) - 1
        return y / 7.0
    if timbre == "fm":
        mod = np.sin(2 * np.pi * fm_ratio * phase)
        return np.sin(2 * np.pi * phase + fm_index * mod)
    if timbre == "bell":
        y = np.zeros_like(phase)
        for ratio, amp in ((1.0, 1.0), (2.76, 0.5), (5.4, 0.28), (8.9, 0.12)):
            y += amp * np.sin(2 * np.pi * ratio * phase)
        return y / 1.9
    raise ValueError(timbre)


LEAD_TIMBRES = ["supersaw", "saw", "square", "fm", "pulse", "triangle"]
PLUCK_TIMBRES = ["fm", "saw", "triangle", "square", "karplus"]


def render_note(midi, dur, timbre, rng, attack=0.005, decay=0.25, sustain=0.7,
                release=0.08, glide_from=None, glide_tau=0.04,
                vibrato_cents=0.0, vibrato_rate=5.5, cutoff=None,
                cutoff_env_amt=0.0, fm_ratio=2.0, fm_index=3.0):
    """Une note monophonique avec enveloppe, glide et filtre éventuels."""
    n = int(round(dur * SR))
    t = np.arange(n) / SR
    f_target = midi_freq(midi)
    if glide_from is not None and glide_from != midi:
        f0 = midi_freq(glide_from)
        freq = f_target + (f0 - f_target) * np.exp(-t / max(glide_tau, 0.005))
    else:
        freq = np.full(n, f_target)
    if vibrato_cents > 0:
        depth = vibrato_cents * np.minimum(t / 0.25, 1.0)
        freq = freq * 2 ** (depth * np.sin(2 * np.pi * vibrato_rate * t) / 1200)
    if timbre == "karplus":
        y = karplus_strong(f_target, dur, rng)
    else:
        y = render_tone(freq, timbre, rng, fm_ratio, fm_index)
    env = env_adsr(n, attack, decay, sustain, release)
    y = y * env
    if cutoff is not None:
        if cutoff_env_amt > 0:
            cut = cutoff * (1 + cutoff_env_amt * env)
            y = filt_sweep(y, cut)
        else:
            y = filt(y, cutoff, "low")
    return y


def karplus_strong(freq, dur, rng, damping=0.996):
    n = int(round(dur * SR))
    period = max(int(round(SR / freq)), 2)
    buf = rng.standard_normal(period)
    y = np.zeros(n)
    idx = 0
    prev = 0.0
    damp = float(np.clip(damping, 0.98, 0.9995))
    for i in range(n):
        cur = buf[idx]
        y[i] = cur
        buf[idx] = damp * 0.5 * (cur + prev)
        prev = cur
        idx = (idx + 1) % period
    return y


# ---------------------------------------------------------------------------
# Génération mélodique
# ---------------------------------------------------------------------------

RHYTHM_TEMPLATES = [
    [1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0],      # croches
    [1, 0, 0, 1, 0, 0, 1, 0, 1, 0, 0, 1, 0, 0, 1, 0],      # syncopé
    [1, 0, 1, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 1, 0, 0],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],      # doubles
    [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0],      # aéré
    [1, 0, 1, 0, 0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 0, 0],
    [1, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0, 1, 0],
    [1, 0, 1, 0, 1, 1, 0, 1, 0, 0, 1, 0, 1, 0, 0, 1],
]


def generate_melody(rng, tonic_midi, scale_name, progression, bars, base_octave=12):
    """Retourne des événements (mesure, pas16, durée_pas, midi, vélocité).

    Motif d'une mesure répété avec variations, notes ancrées sur les accords.
    """
    scale = SCALES[scale_name]
    template = RHYTHM_TEMPLATES[int(rng.integers(0, len(RHYTHM_TEMPLATES)))]

    def degree_to_midi(degree, chord_root):
        octaves, deg = divmod(degree, len(scale))
        return tonic_midi + base_octave + scale[deg] + 12 * octaves

    # Motif : degrés relatifs, contour aléatoire borné
    motif = []
    deg = int(rng.integers(2, 6))
    for s in range(16):
        if template[s]:
            step = int(rng.choice([-2, -1, -1, 0, 1, 1, 2, 3]))
            deg = int(np.clip(deg + step, 0, 11))
            motif.append((s, deg))
    if not motif:
        motif = [(0, 4), (4, 5), (8, 4), (12, 3)]

    events = []
    for b in range(bars):
        off, quality = progression[b % len(progression)]
        chord_root = tonic_midi + off
        chord_pcs = {(chord_root + iv) % 12 for iv in CHORDS[quality]}
        bar_events = []
        for j, (s, d) in enumerate(motif):
            dd = d
            if b > 0 and rng.random() < 0.3:
                dd = int(np.clip(dd + rng.choice([-1, 1]), 0, 11))
            if b == bars - 1 and j == len(motif) - 1:
                dd = 0  # résolution sur la tonique
            midi = degree_to_midi(dd, chord_root)
            # Ancrage accord sur les temps forts
            if s % 4 == 0 and midi % 12 not in chord_pcs:
                for cand in (midi - 1, midi + 1, midi - 2, midi + 2):
                    if cand % 12 in chord_pcs:
                        midi = cand
                        break
            bar_events.append([s, midi])
        # Durées : jusqu'à l'événement suivant (legato partiel)
        for j, (s, midi) in enumerate(bar_events):
            nxt = bar_events[j + 1][0] if j + 1 < len(bar_events) else 16
            dur_steps = max(nxt - s, 1)
            if rng.random() < 0.25:
                dur_steps = max(dur_steps - 1, 1)
            vel = 0.75 + 0.25 * rng.random() if s % 4 else 0.9 + 0.1 * rng.random()
            events.append((b, s, dur_steps, midi, float(vel)))
    return events


def render_melody_loop(events, bpm, bars, timbre, rng, glide=False,
                       vibrato_cents=0.0, cutoff=5200, wet=0.3,
                       attack=0.006, decay=0.3, sustain=0.65, tail=0.35):
    beat = 60 / bpm
    bar = beat * 4
    step = bar / 16
    total = bar * bars
    n = int(round(total * SR))
    buf = np.zeros(n)
    prev_midi = None
    for (b, s, dur_steps, midi, vel) in events:
        dur = dur_steps * step + tail
        note = render_note(
            midi, dur, timbre, rng, attack=attack, decay=decay,
            sustain=sustain, release=min(0.12, dur * 0.4),
            glide_from=prev_midi if glide else None,
            vibrato_cents=vibrato_cents if dur_steps >= 4 else 0.0,
            cutoff=cutoff, cutoff_env_amt=0.8,
            fm_ratio=float(rng.choice([1.0, 2.0, 3.01])),
            fm_index=float(rng.uniform(1.5, 4.0)))
        pos = int(round((b * bar + s * step) * SR))
        add_circular(buf, note * vel * 0.55, pos)
        prev_midi = midi
    buf = circular_delay(buf, beat * 0.75, mix=0.22 * wet / 0.3 if wet else 0)
    if wet > 0:
        buf = reverb(buf, rng, mix=wet * 0.55, decay_s=1.3, circular=True)
    return finalize_loop(buf)


# ---------------------------------------------------------------------------
# Voix par formants (aucune voix réelle)
# ---------------------------------------------------------------------------

# Formants F1/F2/F3 (Hz), valeurs approchées voix féminine / masculine
FORMANTS = {
    "a": ((800, 1150, 2800), (730, 1090, 2440)),
    "e": ((500, 1800, 2500), (530, 1840, 2480)),
    "i": ((320, 2300, 3000), (270, 2290, 3010)),
    "o": ((450, 900, 2600), (570, 840, 2410)),
    "u": ((350, 800, 2300), (300, 870, 2240)),
}
VOWELS = list(FORMANTS.keys())


def formant_filter(x, vowel, female=True, morph_to=None, morph_frac=0.0):
    src = FORMANTS[vowel][0 if female else 1]
    if morph_to is not None and morph_frac > 0:
        dst = FORMANTS[morph_to][0 if female else 1]
        src = tuple(a + (b - a) * morph_frac for a, b in zip(src, dst))
    y = np.zeros_like(x)
    gains = (1.0, 0.55, 0.28)
    for f, g in zip(src, gains):
        bw = max(f * 0.16, 70)
        y += g * filt(x, [f - bw / 2, f + bw / 2], "band", order=2)
    return y


def render_voice_note(midi, dur, vowel, rng, female=True, attack=0.03,
                      release=0.09, vibrato_cents=22.0, glide_from=None,
                      onset="none", morph_to=None, breath=0.05):
    n = int(round(dur * SR))
    t = np.arange(n) / SR
    f_target = midi_freq(midi)
    if glide_from is not None and glide_from != midi:
        f0 = midi_freq(glide_from)
        freq = f_target + (f0 - f_target) * np.exp(-t / 0.05)
    else:
        freq = np.full(n, f_target)
    depth = vibrato_cents * np.minimum(t / 0.3, 1.0)
    freq = freq * 2 ** (depth * np.sin(2 * np.pi * rng.uniform(4.8, 6.2) * t) / 1200)
    # Source glottique : harmoniques en 1/k^1.1 + souffle
    phase = np.cumsum(freq) / SR
    src = np.zeros(n)
    k = 1
    fmax = float(np.max(freq))
    while k * fmax < 6500 and k <= 40:
        src += np.sin(2 * np.pi * k * phase) / (k ** 1.1)
        k += 1
    src *= 0.7
    if breath > 0:
        src += filt(noise_arr(n, rng), 3500, "high") * breath
    # Morphing de voyelle en deux moitiés filtrées puis fondu
    if morph_to is not None:
        y1 = formant_filter(src, vowel, female)
        y2 = formant_filter(src, morph_to, female)
        ramp = np.clip((t / dur - 0.35) / 0.4, 0, 1)
        y = y1 * (1 - ramp) + y2 * ramp
    else:
        y = formant_filter(src, vowel, female)
    y = filt(y, 110, "high", order=2)
    env = env_adsr(n, attack, 0.12, 0.85, release)
    y = y * env
    if onset == "burst":
        burst_len = min(int(0.02 * SR), n)
        y[:burst_len] += filt(noise_arr(burst_len, rng), [1800, 5200], "band") \
            * np.exp(-np.arange(burst_len) / (0.006 * SR)) * 0.5
    elif onset == "nasal":
        hum_len = min(int(0.06 * SR), n)
        tt = np.arange(hum_len) / SR
        y[:hum_len] += np.sin(2 * np.pi * 120 * tt) * np.exp(-tt / 0.03) * 0.35
    return y


# ---------------------------------------------------------------------------
# Batteries et percussions
# ---------------------------------------------------------------------------

def _kick_audio(rng, f0, f1, tau_p, tau_a, click, drive):
    dur = max(0.3, tau_a * 5.5)
    t = t_axis(dur)
    freq = f1 + (f0 - f1) * np.exp(-t / tau_p)
    phase = 2 * np.pi * np.cumsum(freq) / SR
    body = np.sin(phase) * np.exp(-t / tau_a)
    body += rng.uniform(0.1, 0.35) * np.sin(2 * phase) * np.exp(-t / (tau_a * 0.4))
    clk = filt(noise_arr(len(t), rng), rng.uniform(2500, 4500), "high") \
        * np.exp(-t / 0.0025) * click
    return soft_clip(body + clk, drive)


KICK_CLUSTERS = [
    ("Deep",   dict(f0=(130, 170), f1=(38, 46), tp=(0.05, 0.08), ta=(0.16, 0.24), clk=(0.25, 0.45), drv=(1.0, 1.3))),
    ("Punchy", dict(f0=(175, 215), f1=(52, 64), tp=(0.02, 0.035), ta=(0.06, 0.1), clk=(0.7, 1.0), drv=(1.4, 1.8))),
    ("Techno", dict(f0=(145, 180), f1=(45, 54), tp=(0.03, 0.05), ta=(0.1, 0.15), clk=(0.5, 0.75), drv=(1.7, 2.2))),
    ("Afro",   dict(f0=(115, 140), f1=(50, 60), tp=(0.06, 0.09), ta=(0.14, 0.19), clk=(0.2, 0.4), drv=(0.9, 1.1))),
    ("House",  dict(f0=(145, 165), f1=(47, 55), tp=(0.04, 0.055), ta=(0.11, 0.15), clk=(0.4, 0.6), drv=(1.2, 1.45))),
    ("Sub",    dict(f0=(100, 125), f1=(35, 42), tp=(0.08, 0.11), ta=(0.22, 0.3), clk=(0.12, 0.25), drv=(0.95, 1.1))),
    ("808",    dict(f0=(120, 160), f1=(40, 55), tp=(0.05, 0.09), ta=(0.4, 0.75), clk=(0.15, 0.35), drv=(1.0, 1.25))),
]


def gen_kick(rng, idx):
    sub, p = KICK_CLUSTERS[int(rng.integers(0, len(KICK_CLUSTERS)))]
    u = lambda k: float(rng.uniform(*p[k]))
    audio = finalize(_kick_audio(rng, u("f0"), u("f1"), u("tp"), u("ta"), u("clk"), u("drv")))
    tags = ["kick", sub.lower(), rng.choice(MOODS)]
    return audio, f"Kick_{sub}_{idx:04d}", f"{sub} Kick {idx:04d}", None, None, tags


def gen_snare(rng, idx):
    subs = ["Classic", "Tight", "Bright", "Deep", "Fat", "Rimshot"]
    sub = subs[int(rng.integers(0, len(subs)))]
    dur = 0.4
    t = t_axis(dur)
    bf = float(rng.uniform(150, 265))
    tone_amt = float(rng.uniform(0.45, 1.0))
    nd = float(rng.uniform(0.04, 0.14))
    lo = float(rng.uniform(900, 1600))
    hi = lo + float(rng.uniform(3500, 6000))
    n = filt(noise_arr(len(t), rng), [lo, hi], "band") * env_exp(dur, 0.001, nd)
    body = np.sin(2 * np.pi * bf * t) * np.exp(-t / rng.uniform(0.05, 0.09)) * tone_amt
    body += 0.4 * np.sin(2 * np.pi * bf * rng.uniform(1.7, 2.1) * t) * np.exp(-t / 0.04) * tone_amt
    y = n * rng.uniform(0.8, 1.0) + body
    if rng.random() < 0.3:
        y += filt(noise_arr(len(t), rng), [900, 3200], "band") * np.exp(-t / 0.1) * 0.25
    if sub == "Rimshot":
        y += np.sin(2 * np.pi * rng.uniform(700, 900) * t) * np.exp(-t / 0.02) * 0.6
    audio = finalize(soft_clip(y, float(rng.uniform(1.0, 1.5))))
    return audio, f"Snare_{sub}_{idx:04d}", f"{sub} Snare {idx:04d}", None, None, \
        ["snare", sub.lower(), rng.choice(MOODS)]


def gen_clap(rng, idx):
    subs = ["Classic", "Wide", "Tight", "Afro", "Layered"]
    sub = subs[int(rng.integers(0, len(subs)))]
    dur = 0.5
    t = t_axis(dur)
    lo = float(rng.uniform(800, 1100))
    n = filt(noise_arr(len(t), rng), [lo, lo + rng.uniform(1800, 2600)], "band")
    spread = float(rng.uniform(0.007, 0.018))
    bursts = int(rng.integers(3, 6))
    env = np.zeros_like(t)
    for i in range(bursts):
        off = spread * i
        env += np.exp(-np.maximum(t - off, 0) / 0.008) * (t >= off) * (0.65 if i < bursts - 1 else 1.0)
    env += np.exp(-t / float(rng.uniform(0.09, 0.24))) * 0.5
    y = n * env
    if sub == "Layered":
        y += filt(noise_arr(len(t), rng), [2500, 6000], "band") * np.exp(-t / 0.06) * 0.3
    audio = finalize(y)
    return audio, f"Clap_{sub}_{idx:04d}", f"{sub} Clap {idx:04d}", None, None, \
        ["clap", sub.lower(), rng.choice(MOODS)]


def gen_hat(rng, idx):
    kind = str(rng.choice(["Closed", "Closed", "Open", "Pedal"]))
    if kind == "Closed":
        dur, decay = float(rng.uniform(0.08, 0.18)), float(rng.uniform(0.015, 0.05))
    elif kind == "Open":
        dur, decay = float(rng.uniform(0.4, 0.8)), float(rng.uniform(0.15, 0.36))
    else:
        dur, decay = float(rng.uniform(0.15, 0.28)), float(rng.uniform(0.05, 0.1))
    bright = float(rng.uniform(6500, 10000))
    t = t_axis(dur)
    n = filt(noise_arr(len(t), rng), bright, "high")
    base = float(rng.uniform(7500, 9000))
    metal = sum(np.sign(np.sin(2 * np.pi * base * r * t)) * 0.12
                for r in (1.0, 1.25, 1.52, 1.79, 2.1))
    metal = filt(metal, bright, "high")
    audio = finalize((n * rng.uniform(0.7, 0.9) + metal) * env_exp(dur, 0.0008, decay))
    return audio, f"Hat_{kind}_{idx:04d}", f"{kind} Hat {idx:04d}", None, None, \
        ["hat", kind.lower(), rng.choice(MOODS)]


def _perc_shaker(rng):
    dur = float(rng.uniform(0.22, 0.38))
    t = t_axis(dur)
    n = filt(noise_arr(len(t), rng), [rng.uniform(3800, 5000), rng.uniform(8000, 10000)], "band")
    c1, c2 = rng.uniform(0.02, 0.045), rng.uniform(0.12, 0.2)
    env = np.exp(-((t - c1) ** 2) / (2 * 0.03 ** 2)) + rng.uniform(0.4, 0.85) * \
        np.exp(-((t - c2) ** 2) / (2 * 0.035 ** 2))
    return n * env


def _perc_tambourine(rng):
    dur = 0.5
    t = t_axis(dur)
    n = filt(noise_arr(len(t), rng), rng.uniform(6500, 8000), "high") * env_exp(dur, 0.001, rng.uniform(0.09, 0.16))
    base = float(rng.uniform(5800, 6800))
    jingle = sum(np.sin(2 * np.pi * base * r * t) * np.exp(-t / rng.uniform(0.18, 0.3)) * 0.15
                 for r in (1.0, 1.35, 1.76, 2.16))
    return n + jingle


def _perc_membrane(rng, f0, f1, decay):
    dur = 0.4
    t = t_axis(dur)
    freq = f1 + (f0 - f1) * np.exp(-t / 0.03)
    phase = 2 * np.pi * np.cumsum(freq) / SR
    tone = np.sin(phase) * np.exp(-t / decay)
    tone += 0.3 * np.sin(2 * phase) * np.exp(-t / (decay * 0.5))
    tap = filt(noise_arr(len(t), rng), 2000, "high") * np.exp(-t / 0.004) * rng.uniform(0.25, 0.5)
    return tone + tap


def _perc_cowbell(rng):
    dur = 0.35
    t = t_axis(dur)
    f1 = float(rng.uniform(520, 620))
    y = np.sign(np.sin(2 * np.pi * f1 * t)) * 0.4 + np.sign(np.sin(2 * np.pi * f1 * 1.5 * t)) * 0.35
    return filt(y, [400, 3500], "band") * env_exp(dur, 0.001, rng.uniform(0.08, 0.18))


def _perc_triangle(rng):
    dur = 0.7
    t = t_axis(dur)
    f = float(rng.uniform(4200, 5600))
    y = np.sin(2 * np.pi * f * t) + 0.4 * np.sin(2 * np.pi * f * 2.76 * t)
    return y * env_exp(dur, 0.001, rng.uniform(0.25, 0.45))


def _perc_guiro(rng):
    dur = float(rng.uniform(0.3, 0.5))
    t = t_axis(dur)
    n = filt(noise_arr(len(t), rng), [1500, 4500], "band")
    pulses = int(rng.integers(6, 12))
    env = np.zeros_like(t)
    for i in range(pulses):
        c = dur * (i + 0.5) / pulses
        env += np.exp(-((t - c) ** 2) / (2 * 0.008 ** 2))
    return n * env * np.linspace(1, 0.4, len(t))


def _perc_wood(rng, kind):
    if kind == "Woodblock":
        f = float(rng.uniform(650, 900))
        dur, d1, ratio = 0.16, 0.03, 2.76
    elif kind == "Clave":
        f = float(rng.uniform(2100, 2700))
        dur, d1, ratio = 0.13, 0.018, 1.5
    else:  # Rim
        f = float(rng.uniform(750, 920))
        dur, d1, ratio = 0.13, 0.02, 1.9
    t = t_axis(dur)
    y = np.sin(2 * np.pi * f * t) * np.exp(-t / d1)
    y += 0.45 * np.sin(2 * np.pi * f * ratio * t) * np.exp(-t / (d1 * 0.45))
    if kind == "Rim":
        y += filt(noise_arr(len(t), rng), [1300, 2800], "band") * np.exp(-t / 0.012)
    return y


PERC_KINDS = ["Shaker", "Tambourine", "CongaHi", "CongaLo", "Bongo", "Rim",
              "Woodblock", "Clave", "Cowbell", "Triangle", "Guiro", "Cabasa"]


def gen_percussion(rng, idx):
    kind = PERC_KINDS[int(rng.integers(0, len(PERC_KINDS)))]
    if kind == "Shaker":
        y = _perc_shaker(rng)
    elif kind == "Tambourine":
        y = _perc_tambourine(rng)
    elif kind == "CongaHi":
        y = _perc_membrane(rng, rng.uniform(430, 490), rng.uniform(280, 330), rng.uniform(0.09, 0.14))
    elif kind == "CongaLo":
        y = _perc_membrane(rng, rng.uniform(300, 350), rng.uniform(185, 225), rng.uniform(0.13, 0.19))
    elif kind == "Bongo":
        y = _perc_membrane(rng, rng.uniform(490, 560), rng.uniform(330, 390), rng.uniform(0.07, 0.11))
    elif kind == "Cowbell":
        y = _perc_cowbell(rng)
    elif kind == "Triangle":
        y = _perc_triangle(rng)
    elif kind == "Guiro":
        y = _perc_guiro(rng)
    elif kind == "Cabasa":
        dur = float(rng.uniform(0.25, 0.4))
        t = t_axis(dur)
        n = filt(noise_arr(len(t), rng), [5000, 11000], "band")
        env = np.exp(-((t - 0.05) ** 2) / (2 * 0.04 ** 2)) + 0.6 * np.exp(-((t - 0.18) ** 2) / (2 * 0.05 ** 2))
        y = n * env
    else:
        y = _perc_wood(rng, kind)
    audio = finalize(y)
    name = {"CongaHi": "Conga Hi", "CongaLo": "Conga Lo"}.get(kind, kind)
    return audio, f"Perc_{kind}_{idx:04d}", f"{name} {idx:04d}", None, None, \
        ["percussion", kind.lower(), rng.choice(MOODS)]


def gen_tom(rng, idx):
    size = str(rng.choice(["Hi", "Mid", "Lo", "Floor"]))
    ranges = {"Hi": (240, 330), "Mid": (180, 240), "Lo": (130, 185), "Floor": (90, 135)}
    f1 = float(rng.uniform(*ranges[size]))
    f0 = f1 * float(rng.uniform(1.25, 1.6))
    decay = float(rng.uniform(0.16, 0.5))
    dur = max(0.5, decay * 4)
    t = t_axis(dur)
    if rng.random() < 0.25:  # tom FM
        phase = 2 * np.pi * np.cumsum(f1 + (f0 - f1) * np.exp(-t / 0.04)) / SR
        y = np.sin(phase + rng.uniform(1.5, 3.5) * np.sin(2 * np.pi * f1 * 1.5 * t) * np.exp(-t / 0.08))
        y *= np.exp(-t / decay)
    else:
        y = _perc_membrane(rng, f0, f1, decay)[:len(t)]
        if len(y) < len(t):
            y = np.pad(y, (0, len(t) - len(y)))
    audio = finalize(soft_clip(y, float(rng.uniform(1.0, 1.4))))
    return audio, f"Tom_{size}_{idx:04d}", f"{size} Tom {idx:04d}", None, None, \
        ["tom", size.lower(), rng.choice(MOODS)]


# ---------------------------------------------------------------------------
# Basses
# ---------------------------------------------------------------------------

BASS_KINDS = ["Sub", "Saw", "Square", "Reese", "FM", "Pluck", "Wobble", "808", "Growl"]


def _bass_tone(freq, kind, dur, rng):
    t = t_axis(dur)
    n = len(t)
    freq_arr = np.full(n, freq)
    if kind == "808":
        freq_arr = freq * (1 + rng.uniform(0.6, 1.2) * np.exp(-t / 0.04))
        y = np.sin(2 * np.pi * np.cumsum(freq_arr) / SR)
        y += 0.15 * np.sin(4 * np.pi * np.cumsum(freq_arr) / SR)
        return y * env_adsr(n, 0.003, dur * 0.6, 0.25, 0.15)
    if kind == "Sub":
        y = render_tone(freq_arr, "sine", rng)
        return y * env_adsr(n, 0.004, dur * 0.5, 0.5, 0.08)
    if kind == "Saw":
        y = render_tone(freq_arr, "saw", rng)
        y = filt_sweep(y, freq * rng.uniform(6, 12) * (0.4 + env_adsr(n, 0.003, 0.2, 0.3, 0.1)))
        return soft_clip(y, 1.4) * env_adsr(n, 0.003, dur * 0.45, 0.55, 0.07)
    if kind == "Square":
        y = render_tone(freq_arr, "square", rng)
        y = filt(y, rng.uniform(700, 1200), "low")
        return y * env_adsr(n, 0.003, dur * 0.4, 0.6, 0.06)
    if kind == "Reese":
        y = np.zeros(n)
        for det in (-7, 0, 7):
            y += 2 * ((freq * 2 ** (det / 1200) * t) % 1.0) - 1
        y = filt(y / 3, rng.uniform(380, 620), "low")
        return soft_clip(y, 1.5) * env_adsr(n, 0.004, dur * 0.5, 0.6, 0.08)
    if kind == "FM":
        idx_env = env_adsr(n, 0.002, 0.25, 0.35, 0.08)
        y = render_tone(freq_arr, "fm", rng, fm_ratio=float(rng.choice([1.0, 2.0, 3.0])),
                        fm_index=1.0)
        # index FM modulé par l'enveloppe via ré-rendu approché
        mod = np.sin(2 * np.pi * freq * rng.choice([1.0, 2.0]) * t)
        y = np.sin(2 * np.pi * freq * t + rng.uniform(2, 5) * idx_env * mod)
        return y * env_adsr(n, 0.003, dur * 0.45, 0.5, 0.07)
    if kind == "Pluck":
        y = render_tone(freq_arr, "saw", rng)
        y = filt_sweep(y, freq * 14 * (0.25 + env_adsr(n, 0.002, 0.12, 0.15, 0.05)))
        y += 0.6 * np.sin(2 * np.pi * freq * t) * env_adsr(n, 0.002, 0.25, 0.2, 0.05)
        return y * env_adsr(n, 0.002, 0.3, 0.25, 0.06)
    if kind == "Wobble":
        y = render_tone(freq_arr, "saw", rng)
        lfo = 0.5 + 0.5 * np.sin(2 * np.pi * rng.uniform(2, 8) * t)
        y = filt_sweep(y, 150 + 1400 * lfo ** 2)
        return soft_clip(y, 1.3) * env_adsr(n, 0.005, dur * 0.5, 0.7, 0.08)
    if kind == "Growl":
        mod = np.sin(2 * np.pi * freq * 1.5 * t)
        y = np.sin(2 * np.pi * freq * t + rng.uniform(3, 6) * mod)
        y = filt_sweep(y, 300 + 2200 * env_adsr(n, 0.01, 0.35, 0.4, 0.1))
        return soft_clip(y, 2.0) * env_adsr(n, 0.004, dur * 0.5, 0.6, 0.08)
    raise ValueError(kind)


def gen_bass(rng, idx):
    kind = BASS_KINDS[int(rng.integers(0, len(BASS_KINDS)))]
    pc = int(rng.integers(0, 12))
    octave = int(rng.choice([1, 1, 2])) if kind in ("808", "Sub") else int(rng.choice([1, 2, 2]))
    midi = 12 * (octave + 1) + pc
    dur = float(rng.uniform(1.4, 2.4)) if kind == "808" else float(rng.uniform(0.6, 1.3))
    audio = finalize(_bass_tone(midi_freq(midi), kind, dur, rng), fade_ms=3, fade_out_ms=40)
    key = NOTE_NAMES[pc]
    return audio, f"Bass_{kind}_{note_name(midi)}_{idx:04d}", \
        f"{kind} Bass {note_name(midi)} {idx:04d}", None, key, \
        ["bass", kind.lower(), rng.choice(MOODS)]


def gen_bass_loop(rng, idx):
    tonic, minor = pick_key(rng)
    prog = pick_progression(rng, minor)
    bpm = int(rng.integers(120, 141))
    bars = int(rng.choice([2, 4, 4]))
    kind = str(rng.choice(["Saw", "Reese", "Sub", "FM", "Square", "Pluck"]))
    style = str(rng.choice(["offbeat", "rolling", "syncopated", "octave", "rootfifth"]))
    beat = 60 / bpm
    bar = beat * 4
    step = bar / 16
    total = bar * bars
    n = int(round(total * SR))
    buf = np.zeros(n)
    root_base = 36 + tonic  # C2..B2
    if root_base > 47:
        root_base -= 12
    for b in range(bars):
        off, _q = prog[b % len(prog)]
        root = root_base + off
        if root > 50:
            root -= 12
        for s in range(16):
            play, midi = False, root
            if style == "offbeat" and s % 4 == 2:
                play = True
            elif style == "rolling":
                play = rng.random() < 0.92
                midi = root + (12 if s % 8 == 6 else 0)
            elif style == "syncopated":
                play = s in (0, 3, 6, 8, 11, 14) or rng.random() < 0.12
            elif style == "octave":
                play = s % 2 == 0
                midi = root + (12 if (s // 2) % 2 else 0)
            elif style == "rootfifth":
                play = s % 4 in (0, 2)
                midi = root + (7 if s % 8 == 6 else 0)
            if play:
                dur = step * float(rng.uniform(1.6, 2.6))
                note = _bass_tone(midi_freq(midi), kind, dur, rng)
                note = note * env_adsr(len(note), 0.003, 0.15, 0.5, 0.04)
                add_circular(buf, note * 0.6, int(round((b * bar + s * step) * SR)))
    buf = filt_circular(buf, 2400, "low")
    audio = finalize_loop(buf)
    key = key_name(tonic, minor)
    return audio, f"BassLoop_{kind}_{bpm}BPM_{key}_{idx:04d}", \
        f"{kind} Bass Loop {key} {bpm} {idx:04d}", bpm, key, \
        ["bass-loop", kind.lower(), style, rng.choice(MOODS)]


# ---------------------------------------------------------------------------
# Leads, arps, plucks, pads
# ---------------------------------------------------------------------------

def gen_lead(rng, idx):
    tonic, minor = pick_key(rng)
    prog = pick_progression(rng, minor)
    scale_name = str(rng.choice(["minor", "dorian", "minor_pent", "harmonic_minor"])) if minor \
        else str(rng.choice(["major", "major_pent"]))
    bpm = int(rng.integers(120, 141))
    bars = int(rng.choice([2, 4, 4]))
    timbre = LEAD_TIMBRES[int(rng.integers(0, len(LEAD_TIMBRES)))]
    tonic_midi = 57 + tonic  # A3..
    if tonic_midi > 64:
        tonic_midi -= 12
    events = generate_melody(rng, tonic_midi, scale_name, prog, bars,
                             base_octave=int(rng.choice([0, 12])))
    audio = render_melody_loop(
        events, bpm, bars, timbre, rng,
        glide=bool(rng.random() < 0.45),
        vibrato_cents=float(rng.uniform(8, 30)),
        cutoff=float(rng.uniform(3500, 7500)),
        wet=float(rng.uniform(0.2, 0.4)))
    key = key_name(tonic, minor)
    tname = timbre.capitalize()
    return audio, f"LeadPhrase_{tname}_{bpm}BPM_{key}_{idx:04d}", \
        f"{tname} Lead {key} {bpm} {idx:04d}", bpm, key, \
        ["lead", timbre, scale_name.replace("_", "-"), rng.choice(MOODS)]


def gen_lead_note(rng, idx):
    timbre = LEAD_TIMBRES[int(rng.integers(0, len(LEAD_TIMBRES)))]
    midi = int(rng.integers(57, 85))
    dur = float(rng.uniform(0.8, 2.2))
    bend = str(rng.choice(["none", "none", "up", "down"]))
    note = render_note(midi, dur, timbre, rng, attack=float(rng.uniform(0.004, 0.03)),
                       decay=0.35, sustain=float(rng.uniform(0.55, 0.85)),
                       release=0.15, vibrato_cents=float(rng.uniform(10, 35)),
                       cutoff=float(rng.uniform(3000, 8000)), cutoff_env_amt=0.6,
                       fm_ratio=float(rng.choice([1.0, 2.0, 3.01])),
                       fm_index=float(rng.uniform(1.5, 4.0)))
    if bend != "none":
        n = len(note)
        t = np.arange(n) / SR
        semis = rng.uniform(1, 3) * (1 if bend == "up" else -1)
        factor = 2 ** (semis * np.minimum(t / (dur * 0.7), 1) / 12)
        # ré-échantillonnage grossier par interpolation de phase
        pos = np.cumsum(factor)
        pos = pos / pos[-1] * (n - 1)
        note = np.interp(pos, np.arange(n), note)
    if rng.random() < 0.5:
        note = reverb(note, rng, mix=0.18, decay_s=1.1)
    audio = finalize(note, fade_out_ms=60)
    key = NOTE_NAMES[midi % 12]
    tname = timbre.capitalize()
    return audio, f"LeadNote_{tname}_{note_name(midi)}_{idx:04d}", \
        f"{tname} Lead Note {note_name(midi)} {idx:04d}", None, key, \
        ["lead-note", timbre, rng.choice(MOODS)]


def _pad_chord_audio(root_midi, quality, dur, rng, style="supersaw"):
    n = int(round(dur * SR))
    t = np.arange(n) / SR
    y = np.zeros(n)
    for midi in chord_tones(root_midi, quality):
        freq = np.full(n, midi_freq(midi))
        if style == "supersaw":
            y += render_tone(freq, "supersaw", rng) * 0.16
        elif style == "warm":
            y += render_tone(freq, "triangle", rng) * 0.3
            y += render_tone(freq, "sine", rng) * 0.12
        elif style == "strings":
            vib = 2 ** (9 * np.sin(2 * np.pi * 5.2 * t) / 1200)
            y += render_tone(freq * vib, "saw", rng) * 0.11
        elif style == "organ":
            y += render_tone(freq, "square", rng) * 0.14
            y += render_tone(freq * 2, "sine", rng) * 0.05
    return y


def gen_pad(rng, idx):
    tonic, minor = pick_key(rng)
    prog = pick_progression(rng, minor)
    bpm = int(rng.integers(118, 136))
    bars = int(rng.choice([2, 4, 4]))
    style = str(rng.choice(["supersaw", "warm", "strings", "organ", "stabs"]))
    beat = 60 / bpm
    bar = beat * 4
    total = bar * bars
    n = int(round(total * SR))
    buf = np.zeros(n)
    root_base = 48 + tonic
    if root_base > 55:
        root_base -= 12
    if style == "stabs":
        for b in range(bars):
            off, q = prog[b % len(prog)]
            steps = [0, 6, 8, 14] if rng.random() < 0.5 else [0, 4, 8, 12]
            for s in steps:
                chord = _pad_chord_audio(root_base + off, q, beat * 0.9, rng, "supersaw")
                chord *= env_adsr(len(chord), 0.004, 0.12, 0.3, 0.06)
                add_circular(buf, chord * 0.7, int(round((b * bar + s * bar / 16) * SR)))
        buf = circular_delay(buf, beat * 0.75, mix=0.2)
    else:
        for b in range(bars):
            off, q = prog[b % len(prog)]
            chord = _pad_chord_audio(root_base + off, q, bar, rng, style)
            # fondu croisé aux frontières de mesure pour la continuité
            fade = int(0.08 * SR)
            chord[:fade] *= np.linspace(0.3, 1, fade)
            chord[-fade:] *= np.linspace(1, 0.3, fade)
            add_circular(buf, chord * 0.55, int(round(b * bar * SR)))
        lfo_cycles = int(rng.integers(1, 4))
        t = np.arange(n) / SR
        buf *= 0.85 + 0.15 * np.sin(2 * np.pi * lfo_cycles * t / total)
    buf = filt_circular(buf, float(rng.uniform(900, 2200)), "low")
    buf = reverb(buf, rng, mix=0.25, decay_s=1.6, circular=True)
    audio = finalize_loop(buf)
    key = key_name(tonic, minor)
    sname = style.capitalize()
    return audio, f"Pad_{sname}_{bpm}BPM_{key}_{idx:04d}", \
        f"{sname} Pad {key} {bpm} {idx:04d}", bpm, key, \
        ["pad", style, rng.choice(MOODS)]


def gen_arp_keys(rng, idx):
    tonic, minor = pick_key(rng)
    prog = pick_progression(rng, minor)
    bpm = int(rng.integers(120, 141))
    bars = int(rng.choice([2, 4]))
    mode = str(rng.choice(["arp", "arp", "keys"]))
    beat = 60 / bpm
    bar = beat * 4
    total = bar * bars
    n = int(round(total * SR))
    buf = np.zeros(n)
    root_base = 57 + tonic
    if root_base > 64:
        root_base -= 12
    if mode == "arp":
        timbre = str(rng.choice(["fm", "saw", "square", "triangle", "bell"]))
        pattern_kind = str(rng.choice(["up", "down", "updown", "random", "octave"]))
        steps_per_bar = int(rng.choice([8, 16, 16]))
        step = bar / steps_per_bar
        for b in range(bars):
            off, q = prog[b % len(prog)]
            tones = chord_tones(root_base + off, q) + [root_base + off + 12]
            seq = list(range(len(tones)))
            if pattern_kind == "down":
                seq = seq[::-1]
            elif pattern_kind == "updown":
                seq = seq + seq[-2:0:-1]
            for s in range(steps_per_bar):
                if pattern_kind == "random":
                    midi = tones[int(rng.integers(0, len(tones)))]
                elif pattern_kind == "octave":
                    midi = tones[s % len(tones)] + (12 if s % 2 else 0)
                else:
                    midi = tones[seq[s % len(seq)]]
                if rng.random() < 0.08:
                    continue
                note = render_note(midi, step * 2.4, timbre, rng, attack=0.003,
                                   decay=0.14, sustain=0.25, release=0.05,
                                   cutoff=float(rng.uniform(2500, 6000)),
                                   fm_ratio=float(rng.choice([1.0, 2.0, 3.99])),
                                   fm_index=float(rng.uniform(1.5, 3.5)))
                add_circular(buf, note * 0.45, int(round((b * bar + s * step) * SR)))
        buf = circular_delay(buf, beat * 0.75, mix=0.24)
        label = f"Arp{pattern_kind.capitalize()}"
    else:
        timbre = str(rng.choice(["fm", "triangle", "bell"]))
        for b in range(bars):
            off, q = prog[b % len(prog)]
            steps = [0, 4, 8, 12] if rng.random() < 0.5 else [0, 7, 8, 14]
            for s in steps:
                for midi in chord_tones(root_base + off, q):
                    note = render_note(midi, beat * 1.6, timbre, rng, attack=0.004,
                                       decay=0.4, sustain=0.2, release=0.1,
                                       fm_ratio=1.0, fm_index=float(rng.uniform(1.2, 2.4)))
                    add_circular(buf, note * 0.3, int(round((b * bar + s * bar / 16) * SR)))
        label = "Keys"
    buf = reverb(buf, rng, mix=0.16, decay_s=1.2, circular=True)
    audio = finalize_loop(buf)
    key = key_name(tonic, minor)
    return audio, f"{label}_{bpm}BPM_{key}_{idx:04d}", \
        f"{label} {key} {bpm} {idx:04d}", bpm, key, \
        ["arp" if mode == "arp" else "keys", rng.choice(MOODS)]


def gen_pluck(rng, idx):
    timbre = PLUCK_TIMBRES[int(rng.integers(0, len(PLUCK_TIMBRES)))]
    midi = int(rng.integers(45, 85))
    dur = float(rng.uniform(0.5, 1.6))
    note = render_note(midi, dur, timbre, rng, attack=0.002,
                       decay=float(rng.uniform(0.12, 0.35)), sustain=0.12,
                       release=0.06, cutoff=float(rng.uniform(2200, 6500)),
                       cutoff_env_amt=1.2,
                       fm_ratio=float(rng.choice([1.0, 2.0, 3.01])),
                       fm_index=float(rng.uniform(2.0, 4.5)))
    if rng.random() < 0.35:
        note = reverb(note, rng, mix=0.15, decay_s=0.9)
    audio = finalize(note, fade_out_ms=40)
    key = NOTE_NAMES[midi % 12]
    tname = "Karplus" if timbre == "karplus" else timbre.capitalize()
    return audio, f"Pluck_{tname}_{note_name(midi)}_{idx:04d}", \
        f"{tname} Pluck {note_name(midi)} {idx:04d}", None, key, \
        ["pluck", timbre, rng.choice(MOODS)]


# ---------------------------------------------------------------------------
# Voix
# ---------------------------------------------------------------------------

def gen_voice_phrase(rng, idx):
    tonic, minor = pick_key(rng)
    prog = pick_progression(rng, minor)
    scale_name = "minor" if minor else "major"
    bpm = int(rng.integers(118, 136))
    bars = int(rng.choice([2, 4]))
    female = bool(rng.random() < 0.55)
    tonic_midi = (69 if female else 57) + tonic
    if tonic_midi > (76 if female else 64):
        tonic_midi -= 12
    events = generate_melody(rng, tonic_midi, scale_name, prog, bars, base_octave=0)
    beat = 60 / bpm
    bar = beat * 4
    step = bar / 16
    total = bar * bars
    n = int(round(total * SR))
    buf = np.zeros(n)
    prev_midi = None
    vowel_seq = [str(rng.choice(VOWELS)) for _ in range(4)]
    for (b, s, dur_steps, midi, vel) in events:
        dur = dur_steps * step + 0.25
        vowel = vowel_seq[(b + s // 4) % len(vowel_seq)]
        morph = str(rng.choice(VOWELS)) if rng.random() < 0.3 else None
        note = render_voice_note(
            midi, dur, vowel, rng, female=female,
            attack=float(rng.uniform(0.02, 0.06)), release=0.09,
            vibrato_cents=float(rng.uniform(15, 32)),
            glide_from=prev_midi if rng.random() < 0.6 else None,
            onset=str(rng.choice(["none", "none", "breath", "nasal"])),
            morph_to=morph, breath=float(rng.uniform(0.03, 0.09)))
        add_circular(buf, note * vel * 0.7, int(round((b * bar + s * step) * SR)))
        prev_midi = midi
    buf = circular_delay(buf, beat * 0.75, mix=0.16)
    buf = reverb(buf, rng, mix=0.28, decay_s=1.5, circular=True)
    audio = finalize_loop(buf)
    key = key_name(tonic, minor)
    vname = "Female" if female else "Male"
    return audio, f"VoicePhrase_{vname}_{bpm}BPM_{key}_{idx:04d}", \
        f"{vname} Voice Phrase {key} {bpm} {idx:04d}", bpm, key, \
        ["voice", "phrase", vname.lower(), rng.choice(MOODS)]


def gen_voice_chop(rng, idx):
    tonic, minor = pick_key(rng)
    female = bool(rng.random() < 0.5)
    is_loop = bool(rng.random() < 0.6)
    bpm = int(rng.integers(120, 141))
    scale = SCALES["minor" if minor else "major"]
    base_midi = (72 if female else 60) + tonic
    if base_midi > (79 if female else 67):
        base_midi -= 12
    degrees = [base_midi + s for s in scale] + [base_midi + 12]
    beat = 60 / bpm
    bar = beat * 4
    if is_loop:
        bars = int(rng.choice([1, 2]))
        total = bar * bars
        n = int(round(total * SR))
        buf = np.zeros(n)
        steps = bars * 16
        pattern = RHYTHM_TEMPLATES[int(rng.integers(0, len(RHYTHM_TEMPLATES)))]
        midi = degrees[int(rng.integers(0, len(degrees)))]
        for s in range(steps):
            if not pattern[s % 16]:
                continue
            if rng.random() < 0.55:
                midi = degrees[int(rng.integers(0, len(degrees)))]
            dur = float(rng.uniform(0.09, 0.3))
            note = render_voice_note(
                midi, dur, str(rng.choice(VOWELS)), rng, female=female,
                attack=0.008, release=0.03, vibrato_cents=6.0,
                onset=str(rng.choice(["burst", "none", "nasal", "breath"])),
                breath=0.04)
            add_circular(buf, note * rng.uniform(0.6, 0.9),
                         int(round(s * bar / 16 * SR)))
        buf = circular_delay(buf, beat * 0.75, mix=0.14)
        buf = reverb(buf, rng, mix=0.18, decay_s=1.0, circular=True)
        audio = finalize_loop(buf)
        key = key_name(tonic, minor)
        return audio, f"VoiceChop_{bpm}BPM_{key}_{idx:04d}", \
            f"Voice Chop {key} {bpm} {idx:04d}", bpm, key, \
            ["voice", "chop", "loop", rng.choice(MOODS)]
    # One-shot : syllabes courtes enchaînées
    syllables = int(rng.integers(2, 7))
    pieces = []
    for _ in range(syllables):
        midi = degrees[int(rng.integers(0, len(degrees)))]
        dur = float(rng.uniform(0.1, 0.32))
        note = render_voice_note(
            midi, dur, str(rng.choice(VOWELS)), rng, female=female,
            attack=0.008, release=0.04, vibrato_cents=8.0,
            onset=str(rng.choice(["burst", "none", "nasal"])), breath=0.04)
        pieces.append(note)
        gap = int(rng.uniform(0.01, 0.07) * SR)
        pieces.append(np.zeros(gap))
    audio = finalize(np.concatenate(pieces))
    key = key_name(tonic, minor)
    return audio, f"VoiceChop_{key}_{idx:04d}", \
        f"Voice Chop {key} {idx:04d}", None, key, \
        ["voice", "chop", "one-shot", rng.choice(MOODS)]


def gen_choir_pad(rng, idx):
    tonic, minor = pick_key(rng)
    prog = pick_progression(rng, minor)
    bpm = int(rng.integers(116, 132))
    bars = int(rng.choice([2, 4]))
    beat = 60 / bpm
    bar = beat * 4
    total = bar * bars
    n = int(round(total * SR))
    buf = np.zeros(n)
    root_base = 57 + tonic
    if root_base > 64:
        root_base -= 12
    vowels = [str(rng.choice(["a", "o", "u"])) for _ in range(3)]
    for b in range(bars):
        off, q = prog[b % len(prog)]
        for voice_i, midi in enumerate(chord_tones(root_base + off, q)):
            for detune_midi in (midi, midi):  # deux voix désaccordées par note
                note = render_voice_note(
                    detune_midi, bar + 0.3, vowels[b % len(vowels)], rng,
                    female=bool(voice_i % 2 == 0), attack=float(rng.uniform(0.25, 0.6)),
                    release=0.25, vibrato_cents=float(rng.uniform(10, 20)),
                    morph_to=vowels[(b + 1) % len(vowels)], breath=0.03)
                add_circular(buf, note * 0.22, int(round(b * bar * SR)))
    buf = filt_circular(buf, 3200, "low")
    buf = reverb(buf, rng, mix=0.32, decay_s=1.8, circular=True)
    audio = finalize_loop(buf)
    key = key_name(tonic, minor)
    return audio, f"ChoirPad_{bpm}BPM_{key}_{idx:04d}", \
        f"Choir Pad {key} {bpm} {idx:04d}", bpm, key, \
        ["choir", "pad", "voice", rng.choice(MOODS)]


# ---------------------------------------------------------------------------
# FX
# ---------------------------------------------------------------------------

def _sweep_filter(x, f0, f1, btype="band", chunk=2048):
    y = np.zeros_like(x)
    nch = int(np.ceil(len(x) / chunk))
    for i in range(nch):
        seg = x[i * chunk:(i + 1) * chunk]
        frac = i / max(nch - 1, 1)
        fc = f0 * (f1 / f0) ** frac
        if btype == "band":
            wn = [max(fc * 0.7, 40) / (SR / 2), min(fc * 1.4, 19000) / (SR / 2)]
            sos = butter(2, wn, btype="band", output="sos")
        else:
            sos = butter(2, fc / (SR / 2), btype=btype, output="sos")
        y[i * chunk:(i + 1) * chunk] = sosfilt(sos, seg)
    return y


def gen_fx(rng, idx):
    kind = str(rng.choice([
        "RiserNoise", "RiserTonal", "Downlifter", "Impact", "SubDrop",
        "ReverseCrash", "SweepUp", "SweepDown", "NoiseFall", "Whoosh",
        "Zap", "Laser", "TapeStop", "Glitch", "Siren", "Boom", "Shimmer",
        "SnareRoll", "Crash", "ReverseTone"]))
    if kind == "RiserNoise":
        dur = float(rng.uniform(2.0, 4.0))
        t = t_axis(dur)
        y = _sweep_filter(noise_arr(len(t), rng), rng.uniform(250, 400), rng.uniform(7000, 11000))
        y *= (t / dur) ** rng.uniform(1.3, 1.9)
        audio = finalize(y, fade_ms=5)
    elif kind == "RiserTonal":
        dur = float(rng.uniform(2.0, 3.5))
        t = t_axis(dur)
        f0 = float(rng.uniform(80, 140))
        freq = f0 * 2 ** (rng.uniform(1.5, 2.5) * t / dur)
        phase = 2 * np.pi * np.cumsum(freq) / SR
        y = (np.sin(phase) + 0.3 * np.sin(2 * phase)) * (t / dur) ** 1.3
        y += _sweep_filter(noise_arr(len(t), rng), 500, 7000) * 0.3 * (t / dur)
        audio = finalize(y, fade_ms=5)
    elif kind == "Downlifter":
        dur = float(rng.uniform(2.0, 3.5))
        t = t_axis(dur)
        y = _sweep_filter(noise_arr(len(t), rng), rng.uniform(7000, 10000), rng.uniform(200, 350))
        y *= (1 - t / dur) ** 1.2
        f0 = float(rng.uniform(500, 800))
        freq = f0 * 2 ** (-2 * t / dur)
        y += 0.4 * np.sin(2 * np.pi * np.cumsum(freq) / SR) * (1 - t / dur)
        audio = finalize(y, fade_ms=5)
    elif kind == "Impact":
        dur = float(rng.uniform(1.2, 2.2))
        t = t_axis(dur)
        f1 = float(rng.uniform(26, 40))
        freq = f1 + rng.uniform(90, 140) * np.exp(-t / 0.18)
        y = np.sin(2 * np.pi * np.cumsum(freq) / SR) * np.exp(-t / rng.uniform(0.4, 0.7))
        y += filt(noise_arr(len(t), rng), rng.uniform(700, 1200), "low") * np.exp(-t / 0.12) * 0.8
        audio = finalize(soft_clip(y, 1.3))
    elif kind == "SubDrop":
        dur = float(rng.uniform(1.4, 2.4))
        t = t_axis(dur)
        freq = rng.uniform(24, 34) + rng.uniform(55, 85) * np.exp(-t / 0.5)
        y = np.sin(2 * np.pi * np.cumsum(freq) / SR) * env_exp(dur, 0.01, 0.7)
        audio = finalize(y)
    elif kind == "ReverseCrash":
        dur = float(rng.uniform(1.6, 2.6))
        t = t_axis(dur)
        y = filt(noise_arr(len(t), rng), rng.uniform(5500, 7500), "high") * (t / dur) ** 2.2
        audio = finalize(y, fade_ms=1)
    elif kind == "SweepUp":
        dur = float(rng.uniform(0.7, 1.4))
        t = t_axis(dur)
        y = _sweep_filter(noise_arr(len(t), rng), rng.uniform(300, 600), rng.uniform(10000, 14000))
        y *= np.sin(np.pi * t / dur) ** 0.7
        audio = finalize(y, fade_ms=5)
    elif kind == "SweepDown":
        dur = float(rng.uniform(0.7, 1.4))
        t = t_axis(dur)
        y = _sweep_filter(noise_arr(len(t), rng), rng.uniform(10000, 14000), rng.uniform(300, 600))
        y *= np.sin(np.pi * t / dur) ** 0.7
        audio = finalize(y, fade_ms=5)
    elif kind == "NoiseFall":
        dur = float(rng.uniform(1.2, 2.0))
        t = t_axis(dur)
        y = _sweep_filter(noise_arr(len(t), rng), rng.uniform(5000, 7000), 300, btype="low")
        y *= np.exp(-t / rng.uniform(0.45, 0.75))
        audio = finalize(y, fade_ms=5)
    elif kind == "Whoosh":
        dur = float(rng.uniform(0.5, 1.1))
        t = t_axis(dur)
        y = _sweep_filter(noise_arr(len(t), rng), rng.uniform(600, 900), rng.uniform(3000, 5000))
        y *= np.sin(np.pi * t / dur) ** 1.4
        audio = finalize(y, fade_ms=5)
    elif kind == "Zap":
        dur = float(rng.uniform(0.25, 0.6))
        t = t_axis(dur)
        f0 = float(rng.uniform(1200, 2000))
        freq = f0 * np.exp(-t / rng.uniform(0.05, 0.1)) + 120
        y = np.sign(np.sin(2 * np.pi * np.cumsum(freq) / SR)) * np.exp(-t / 0.09)
        audio = finalize(filt(y, [200, 9000], "band"))
    elif kind == "Laser":
        dur = float(rng.uniform(0.4, 0.9))
        t = t_axis(dur)
        f0 = float(rng.uniform(1600, 2400))
        freq = f0 * 2 ** (-3 * t / dur)
        y = np.sin(2 * np.pi * np.cumsum(freq) / SR) * np.exp(-t / (dur * 0.5))
        audio = finalize(y)
    elif kind == "TapeStop":
        dur = float(rng.uniform(0.8, 1.6))
        t = t_axis(dur)
        f0 = float(rng.uniform(300, 500))
        freq = f0 * (1 - 0.97 * (t / dur) ** 1.6)
        y = render_tone(freq, "saw", rng) * (1 - t / dur)
        y = filt(y, 2500, "low")
        audio = finalize(y, fade_ms=5)
    elif kind == "Glitch":
        dur = float(rng.uniform(0.6, 1.4))
        n = int(dur * SR)
        y = np.zeros(n)
        pos = 0
        while pos < n:
            seg = int(rng.uniform(0.01, 0.06) * SR)
            seg = min(seg, n - pos)
            if rng.random() < 0.55:
                f = float(rng.uniform(200, 3000))
                y[pos:pos + seg] = np.sin(2 * np.pi * f * np.arange(seg) / SR) * rng.uniform(0.4, 0.9)
            else:
                y[pos:pos + seg] = rng.standard_normal(seg) * rng.uniform(0.2, 0.6)
            pos += seg + int(rng.uniform(0, 0.02) * SR)
        audio = finalize(y, fade_ms=1)
    elif kind == "Siren":
        dur = float(rng.uniform(1.5, 3.0))
        t = t_axis(dur)
        f0 = float(rng.uniform(600, 900))
        freq = f0 * (1 + 0.35 * np.sin(2 * np.pi * rng.uniform(0.4, 0.8) * t))
        y = np.sin(2 * np.pi * np.cumsum(freq) / SR) * np.sin(np.pi * t / dur) ** 0.5
        audio = finalize(y, fade_ms=5)
    elif kind == "Boom":
        dur = float(rng.uniform(1.8, 3.0))
        t = t_axis(dur)
        freq = rng.uniform(24, 32) + 60 * np.exp(-t / 0.3)
        y = np.sin(2 * np.pi * np.cumsum(freq) / SR) * np.exp(-t / rng.uniform(0.7, 1.1))
        y += filt(noise_arr(len(t), rng), 500, "low") * np.exp(-t / 0.2) * 0.5
        audio = finalize(soft_clip(y, 1.4))
    elif kind == "Shimmer":
        dur = float(rng.uniform(1.5, 3.0))
        t = t_axis(dur)
        y = np.zeros(len(t))
        for _ in range(int(rng.integers(4, 8))):
            f0 = float(rng.uniform(2000, 4500))
            freq = f0 * 2 ** (rng.uniform(0.5, 1.5) * t / dur)
            y += np.sin(2 * np.pi * np.cumsum(freq) / SR) * (t / dur) * 0.2
        audio = finalize(y * np.sin(np.pi * t / dur) ** 0.6, fade_ms=5)
    elif kind == "SnareRoll":
        dur = float(rng.uniform(1.6, 3.0))
        n = int(dur * SR)
        buf = np.zeros(n)
        hits = int(rng.integers(16, 40))
        for i in range(hits):
            frac = i / hits
            pos = int((frac ** 1.6) * (n - int(0.35 * SR)))
            sn = gen_snare(rng, 0)[0]
            seg = min(len(sn), n - pos)
            buf[pos:pos + seg] += sn[:seg] * (0.25 + 0.75 * frac)
        audio = finalize(buf, fade_ms=2)
    elif kind == "Crash":
        dur = float(rng.uniform(1.4, 2.6))
        t = t_axis(dur)
        y = filt(noise_arr(len(t), rng), rng.uniform(5000, 7000), "high") * env_exp(dur, 0.001, rng.uniform(0.4, 0.8))
        base = float(rng.uniform(4500, 6000))
        y += sum(np.sin(2 * np.pi * base * r * t) * np.exp(-t / 0.5) * 0.1
                 for r in (1.0, 1.34, 1.78, 2.4))
        audio = finalize(y)
    else:  # ReverseTone
        dur = float(rng.uniform(1.0, 2.0))
        t = t_axis(dur)
        f = float(rng.uniform(400, 800))
        y = render_tone(np.full(len(t), f), "saw", rng)
        y = filt(y, 3000, "low") * (t / dur) ** 2
        audio = finalize(y, fade_ms=1)
    return audio, f"FX_{kind}_{idx:04d}", f"{kind} FX {idx:04d}", None, None, \
        ["fx", kind.lower(), rng.choice(MOODS)]


# ---------------------------------------------------------------------------
# Boucles mélodiques et batterie
# ---------------------------------------------------------------------------

def gen_melodic_loop(rng, idx):
    tonic, minor = pick_key(rng)
    prog = pick_progression(rng, minor)
    bpm = int(rng.integers(120, 137))
    bars = int(rng.choice([2, 4, 4]))
    style = str(rng.choice(["arp", "padarp", "pluck", "keys"]))
    beat = 60 / bpm
    bar = beat * 4
    total = bar * bars
    n = int(round(total * SR))
    buf = np.zeros(n)
    root_base = 48 + tonic
    if root_base > 55:
        root_base -= 12
    for b in range(bars):
        off, q = prog[b % len(prog)]
        root = root_base + off
        if style in ("padarp", "keys"):
            chord = _pad_chord_audio(root, q, bar, rng, "supersaw" if style == "padarp" else "warm")
            fade = int(0.08 * SR)
            chord[:fade] *= np.linspace(0.3, 1, fade)
            chord[-fade:] *= np.linspace(1, 0.3, fade)
            add_circular(buf, chord * 0.45, int(round(b * bar * SR)))
        if style in ("arp", "padarp", "pluck"):
            steps = 16 if style == "arp" else 8
            step = bar / steps
            tones = chord_tones(root, q, octave_up=1) + [root + 24]
            pattern = [0, 2, 1, 3, 2, 4, 3, 1]
            timbre = "triangle" if style != "pluck" else str(rng.choice(["fm", "karplus", "triangle"]))
            for s in range(steps):
                if style == "pluck" and rng.random() < 0.25:
                    continue
                midi = tones[pattern[s % len(pattern)] % len(tones)]
                note = render_note(midi, step * 2.4, timbre, rng, attack=0.003,
                                   decay=0.16 if style == "arp" else 0.24,
                                   sustain=0.2, release=0.05,
                                   fm_ratio=1.0, fm_index=2.0)
                add_circular(buf, note * 0.4, int(round((b * bar + s * step) * SR)))
        if style == "pluck":
            for beat_i in range(4):
                f = midi_freq(root - 12)
                tt = t_axis(beat * 0.9)
                bass = np.sin(2 * np.pi * f * tt) * env_exp(beat * 0.9, 0.005, 0.22)
                add_circular(buf, bass * 0.4, int(round((b * bar + beat_i * beat) * SR)))
    buf = circular_delay(buf, beat * 0.75, mix=0.24)
    buf = reverb(buf, rng, mix=0.18, decay_s=1.3, circular=True)
    audio = finalize_loop(buf)
    key = key_name(tonic, minor)
    return audio, f"MelodicLoop_{style.capitalize()}_{bpm}BPM_{key}_{idx:04d}", \
        f"Melodic Loop {style} {key} {bpm} {idx:04d}", bpm, key, \
        ["melodic-loop", style, rng.choice(MOODS)]


def gen_drum_loop(rng, idx):
    bpm = int(rng.integers(120, 141))
    bars = int(rng.choice([2, 4, 4]))
    style = str(rng.choice(["techno", "house", "afro", "deep", "driving", "minimal"]))
    beat = 60 / bpm
    bar = beat * 4
    step = bar / 16
    total = bar * bars
    n = int(round(total * SR))
    buf = np.zeros(n)
    swing = float(rng.uniform(0, 0.1)) if style in ("afro", "house", "deep") else 0.0

    kick = gen_kick(rng, 0)[0]
    kick_soft = gen_kick(rng, 0)[0]
    snare = gen_snare(rng, 0)[0]
    clap = gen_clap(rng, 0)[0]
    hat_c = gen_hat(rng, 0)[0]
    hat_o = gen_hat(rng, 0)[0]
    perc = gen_percussion(rng, 0)[0]
    perc2 = gen_percussion(rng, 0)[0]

    def place(hit, gain, b, s):
        off = swing * step if s % 2 == 1 else 0.0
        add_circular(buf, hit * gain, int(round((b * bar + s * step + off) * SR)))

    for b in range(bars):
        last = b == bars - 1
        for s in range(16):
            if style in ("techno", "house", "driving"):
                if s % 4 == 0:
                    place(kick, 1.0, b, s)
                if s % 4 == 2:
                    place(hat_o if style == "driving" else hat_c, 0.4, b, s)
                if s in (4, 12):
                    place(clap if style != "techno" else snare, 0.65, b, s)
                if style == "driving" and s % 2 == 0:
                    place(hat_c, 0.3, b, s)
            elif style == "afro":
                if s in (0, 7, 10) or (s == 3 and rng.random() < 0.5):
                    place(kick if s == 0 else kick_soft, 0.9, b, s)
                if s % 2 == 0:
                    place(perc, 0.4, b, s)
                if s in (4, 12):
                    place(clap, 0.55, b, s)
                if s % 4 == 2:
                    place(perc2, 0.45, b, s)
            elif style == "deep":
                if s % 4 == 0:
                    place(kick_soft, 0.9, b, s)
                if s in (4, 12):
                    place(snare, 0.5, b, s)
                if s % 4 == 2:
                    place(hat_o, 0.35, b, s)
                if rng.random() < 0.15:
                    place(perc, 0.3, b, s)
            else:  # minimal
                if s in (0, 8):
                    place(kick, 0.95, b, s)
                if s == 8:
                    place(snare, 0.55, b, s)
                if s % 4 == 2:
                    place(hat_c, 0.3, b, s)
                if rng.random() < 0.2:
                    place(perc2, 0.35, b, s)
            if last and s >= 12 and rng.random() < 0.5:
                place(snare, 0.35 + 0.1 * (s - 12), b, s)
    audio = finalize_loop(buf)
    return audio, f"DrumLoop_{style.capitalize()}_{bpm}BPM_{idx:04d}", \
        f"{style.capitalize()} Drum Loop {bpm} {idx:04d}", bpm, None, \
        ["drum-loop", style, rng.choice(MOODS)]


GENERATORS = {
    "Kick": gen_kick, "Snare": gen_snare, "Clap": gen_clap, "Hat": gen_hat,
    "Percussion": gen_percussion, "Tom": gen_tom, "Bass": gen_bass,
    "Bass Loop": gen_bass_loop, "Lead": gen_lead, "Lead Note": gen_lead_note,
    "Arp & Keys": gen_arp_keys, "Pluck": gen_pluck,
    "Voice Chop": gen_voice_chop, "Voice Phrase": gen_voice_phrase,
    "Choir Pad": gen_choir_pad, "Pad & Chords": gen_pad, "FX": gen_fx,
    "Melodic Loop": gen_melodic_loop, "Drum Loop": gen_drum_loop,
}


# ---------------------------------------------------------------------------
# Pilote / génération
# ---------------------------------------------------------------------------

def make_rng(category, index, seed_base):
    cat_id = CATEGORIES[category][2]
    return np.random.default_rng(np.random.SeedSequence([seed_base, cat_id, index]))


def generate_one(task):
    category, index, seed_base, pack_dir = task
    t0 = time.perf_counter()
    rng = make_rng(category, index, seed_base)
    audio, stem, name, bpm, key, tags = GENERATORS[category](rng, index)
    folder = CATEGORIES[category][1]
    rel = f"{folder}/{stem}.wav"
    path = os.path.join(pack_dir, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pcm = np.clip(audio, -1, 1)
    wavfile.write(path, SR, (pcm * 32767).astype(np.int16))
    meta = {
        "file": rel, "name": name, "category": category,
        "bpm": bpm, "key": key, "tags": [str(t) for t in tags],
        "duration": round(len(audio) / SR, 2),
    }
    return meta, time.perf_counter() - t0, os.path.getsize(path)


def pack_tasks(pack_name, seed_base, out_dir, pilot_total=None):
    """Liste de tâches (catégorie, index, seed, pack_dir) pour un pack."""
    pack_dir = os.path.join(out_dir, pack_name)
    tasks = []
    for category, start, count in PACKS[pack_name]:
        total = CATEGORIES[category][0]
        n = (total - start) if count is None else count
        if pilot_total is not None:
            n_pilot = max(6, int(round(pilot_total * n / TOTAL_TARGET)))
            n = min(n, n_pilot)
        for i in range(start, start + n):
            tasks.append((category, i, seed_base, pack_dir))
    return tasks


def run_pack(pack_name, seed_base, out_dir, jobs, pilot_total=None):
    tasks = pack_tasks(pack_name, seed_base, out_dir, pilot_total)
    pack_dir = os.path.join(out_dir, pack_name)
    os.makedirs(pack_dir, exist_ok=True)
    results = []
    stats = {}
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        futures = [pool.submit(generate_one, t) for t in tasks]
        for fut in as_completed(futures):
            meta, dt, size = fut.result()
            results.append(meta)
            st = stats.setdefault(meta["category"], {"count": 0, "seconds": 0.0, "bytes": 0})
            st["count"] += 1
            st["seconds"] += dt
            st["bytes"] += size
    wall = time.perf_counter() - t0
    results.sort(key=lambda m: (m["category"], m["file"]))
    with open(os.path.join(pack_dir, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    with open(os.path.join(pack_dir, "LICENSE.txt"), "w", encoding="utf-8") as f:
        f.write(LICENSE_TEXT)
    total_bytes = sum(s["bytes"] for s in stats.values())
    print(f"[{pack_name}] {len(results)} fichiers, {total_bytes / 1e6:.1f} Mo, "
          f"{wall:.1f} s (mur)")
    return {"pack": pack_name, "files": len(results), "bytes": total_bytes,
            "wall_seconds": wall, "categories": stats}


def print_plan():
    print(f"Total cible : {TOTAL_TARGET} samples\n")
    for pack, slices in PACKS.items():
        n = 0
        parts = []
        for category, start, count in slices:
            c = (CATEGORIES[category][0] - start) if count is None else count
            n += c
            parts.append(f"{category} x{c}")
        print(f"{pack:28s} {n:6d} fichiers  ({', '.join(parts)})")
    print()
    for cat, (count, folder, _id) in CATEGORIES.items():
        print(f"  {cat:16s} {count:6d}  -> {folder}/")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Générateur de packs MeloWave (40 000 samples CC0)")
    ap.add_argument("--out", default="packs", help="dossier de sortie")
    ap.add_argument("--pack", action="append", help="pack à générer (répétable)")
    ap.add_argument("--all", action="store_true", help="générer tous les packs")
    ap.add_argument("--pilot", type=int, default=None,
                    help="générer un pilote proportionnel de N fichiers")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--seed-base", type=int, default=DEFAULT_SEED)
    ap.add_argument("--plan", action="store_true", help="afficher le plan et sortir")
    ap.add_argument("--report", default=None, help="écrire un rapport JSON des mesures")
    args = ap.parse_args(argv)

    if args.plan:
        print_plan()
        return 0

    packs = list(PACKS) if (args.all or args.pilot) else (args.pack or [])
    if not packs:
        ap.error("préciser --pack, --all, --pilot ou --plan")
    unknown = [p for p in packs if p not in PACKS]
    if unknown:
        ap.error(f"packs inconnus : {unknown} (choix : {list(PACKS)})")

    os.makedirs(args.out, exist_ok=True)
    reports = []
    for pack in packs:
        reports.append(run_pack(pack, args.seed_base, args.out, args.jobs,
                                pilot_total=args.pilot))
    if args.report:
        with open(args.report, "w", encoding="utf-8") as f:
            json.dump({"seed_base": args.seed_base, "pilot": args.pilot,
                       "packs": reports}, f, indent=2)
        print(f"Rapport : {args.report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
