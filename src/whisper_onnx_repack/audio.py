import librosa
import numpy as np

SAMPLE_RATE = 16_000


def load_audio(path: str) -> np.ndarray:
    """Load an audio file and resample to 16 kHz mono."""
    audio, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True)
    return audio
