import subprocess

import imageio_ffmpeg
import librosa
import numpy as np

SAMPLE_RATE = 16000
MAX_DURATION = 8


def extract_audio_features(path):
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-nostdin",
        "-v", "error",
        "-i", str(path),
        "-vn",
        "-t", str(MAX_DURATION),
        "-ac", "1",
        "-ar", str(SAMPLE_RATE),
        "-f", "f32le",
        "pipe:1",
    ]

    result = subprocess.run(
        command,
        capture_output=True,
        check=True,
        timeout=30,
    )

    audio = np.frombuffer(
        result.stdout,
        dtype=np.float32,
    ).copy()

    if len(audio) < SAMPLE_RATE:
        raise ValueError("Audio must be at least one second long.")

    audio, _ = librosa.effects.trim(audio, top_db=30)

    if len(audio) < SAMPLE_RATE:
        raise ValueError("Insufficient usable audio.")

    if np.sqrt(np.mean(audio ** 2)) < 1e-5:
        raise ValueError("Audio is silent.")

    audio = librosa.util.normalize(audio)

    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=SAMPLE_RATE,
        n_mfcc=20,
        n_fft=512,
        hop_length=160,
    )

    delta = librosa.feature.delta(mfcc)
    delta2 = librosa.feature.delta(mfcc, order=2)

    centroid = librosa.feature.spectral_centroid(
        y=audio,
        sr=SAMPLE_RATE,
        n_fft=512,
        hop_length=160,
    )

    bandwidth = librosa.feature.spectral_bandwidth(
        y=audio,
        sr=SAMPLE_RATE,
        n_fft=512,
        hop_length=160,
    )

    rolloff = librosa.feature.spectral_rolloff(
        y=audio,
        sr=SAMPLE_RATE,
        n_fft=512,
        hop_length=160,
    )

    zcr = librosa.feature.zero_crossing_rate(
        audio,
        frame_length=512,
        hop_length=160,
    )

    features = []

    for matrix in [
        mfcc,
        delta,
        delta2,
        centroid,
        bandwidth,
        rolloff,
        zcr,
    ]:
        features.extend(matrix.mean(axis=1))
        features.extend(matrix.std(axis=1))

    return np.asarray(features, dtype=np.float32)
