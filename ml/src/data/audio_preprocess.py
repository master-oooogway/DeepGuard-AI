from pathlib import Path

import torch
import torchaudio


SAMPLE_RATE = 16000
DURATION = 4
NUM_SAMPLES = SAMPLE_RATE * DURATION

N_FFT = 1024
HOP_LENGTH = 256
N_MELS = 128


def load_audio(audio_path):
    waveform, sample_rate = torchaudio.load(str(audio_path))

    # Convert stereo → mono
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    # Resample
    if sample_rate != SAMPLE_RATE:
        waveform = torchaudio.functional.resample(
            waveform,
            sample_rate,
            SAMPLE_RATE,
        )

    # Fix duration
    if waveform.shape[1] < NUM_SAMPLES:
        padding = NUM_SAMPLES - waveform.shape[1]
        waveform = torch.nn.functional.pad(
            waveform,
            (0, padding),
        )
    else:
        waveform = waveform[:, :NUM_SAMPLES]

    return waveform


def audio_to_mel(audio_path):
    waveform = load_audio(audio_path)

    mel_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
    )

    mel = mel_transform(waveform)

    # Convert power spectrogram to decibel scale
    db_transform = torchaudio.transforms.AmplitudeToDB()

    mel = db_transform(mel)

    # Normalize
    mel = (mel - mel.mean()) / (
        mel.std() + 1e-6
    )

    return mel


def save_mel_image(audio_path, output_path):
    import matplotlib.pyplot as plt

    mel = audio_to_mel(audio_path)

    plt.figure(figsize=(10, 4))
    plt.imshow(
        mel.squeeze(0).numpy(),
        aspect="auto",
        origin="lower",
    )
    plt.axis("off")
    plt.tight_layout(pad=0)

    output_path = Path(output_path)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    plt.savefig(
        output_path,
        bbox_inches="tight",
        pad_inches=0,
    )

    plt.close()


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2:
        print(
            "Usage: python -m ml.src.data.audio_preprocess <audio_file>"
        )
        raise SystemExit(1)

    audio_path = sys.argv[1]

    mel = audio_to_mel(audio_path)

    print("Audio preprocessing successful.")
    print("Tensor shape:", mel.shape)
    print("Sample rate:", SAMPLE_RATE)