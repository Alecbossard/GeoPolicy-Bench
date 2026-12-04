"""Pin and exercise offline transcription on synthetic mono speech."""

import ctypes
import hashlib
import io
import json
import math
import subprocess
from pathlib import Path
from urllib.request import urlretrieve
import wave
import zipfile

import numpy as np
from scipy.signal import resample_poly


SAMPLE_RATE = 16000
MODEL_NAME = "vosk-model-small-en-us-0.15"
MODEL_URL = f"https://alphacephei.com/vosk/models/{MODEL_NAME}.zip"
MODEL_SHA256 = "30f26242c4eb449f948e42cb302dd7a686cb29a3423a8367f99ff41780942498"
FIR = np.array([1, 4, 6, 4, 1], dtype=np.int32)


def sha256(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def prepare_vosk(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    model = directory / MODEL_NAME
    archive = directory / f"{MODEL_NAME}.zip"
    if not archive.exists():
        temporary = archive.with_suffix(".tmp")
        urlretrieve(MODEL_URL, temporary)
        if sha256(temporary) != MODEL_SHA256:
            temporary.unlink()
            raise ValueError(f"Vosk model SHA-256 mismatch for {MODEL_URL}")
        temporary.replace(archive)
    if sha256(archive) != MODEL_SHA256:
        raise ValueError(f"Vosk model SHA-256 mismatch for {archive}")
    # Re-extract the verified archive so local changes cannot silently change model weights.
    with zipfile.ZipFile(archive) as source:
        source.extractall(directory)
    return model


def synthesize(command, phrase, voice, words_per_minute):
    args = [*command, "--stdout", "-v", voice, "-s", str(words_per_minute), phrase]
    result = subprocess.run(args, check=True, capture_output=True, timeout=30)
    with wave.open(io.BytesIO(result.stdout), "rb") as wav:
        if wav.getnchannels() != 1 or wav.getsampwidth() != 2:
            raise ValueError("eSpeak NG must emit mono signed 16-bit PCM")
        source_rate = wav.getframerate()
        samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
    divisor = math.gcd(source_rate, SAMPLE_RATE)
    return resample_poly(samples.astype(np.float64), SAMPLE_RATE // divisor, source_rate // divisor)


def noisy_pcm(samples, snr_db, noise_seed):
    samples = np.asarray(samples, dtype=np.float64)
    peak = float(np.max(np.abs(samples)))
    if not np.isfinite(peak) or peak <= 0:
        raise ValueError("Synthesized speech must have a finite positive peak")
    # Leave clipping headroom at the loudest noise level. Use active samples
    # to define the reference RMS, avoiding silence-dependent SNR.
    clean = samples * (8192.0 / peak)
    active = np.abs(clean) >= 0.02 * np.max(np.abs(clean))
    noise = np.random.default_rng(noise_seed).standard_normal(len(clean))
    if snr_db is None:
        noise.fill(0)
    else:
        signal_rms = np.sqrt(np.mean(clean[active] ** 2))
        noise_rms = np.sqrt(np.mean(noise[active] ** 2))
        noise *= signal_rms / noise_rms * 10 ** (-snr_db / 20)
    mixed = clean + noise
    if np.max(np.abs(mixed)) > 32767:
        raise ValueError("SNR fixture exceeded the PCM clipping headroom")
    return np.rint(mixed).astype("<i2")


def fir_python(samples):
    samples = np.asarray(samples, dtype=np.int16)
    if samples.ndim != 1:
        raise ValueError("Audio filters require a one-dimensional array")
    if len(samples) == 0:
        return samples.copy()
    padded = np.pad(samples.astype(np.int32), (2, 2), mode="edge")
    numerator = np.convolve(padded, FIR, mode="valid")
    # C99 signed division truncates toward zero.
    return np.trunc(numerator / FIR.sum()).astype("<i2")


def load_native_fir(library):
    audio = ctypes.CDLL(str(Path(library).resolve()))
    core = audio.geopolicy_pcm_fir5
    samples_type = np.ctypeslib.ndpointer(dtype=np.int16, ndim=1, flags="C_CONTIGUOUS")
    core.argtypes = [samples_type, samples_type, ctypes.c_size_t]
    core.restype = None

    def filter_pcm(samples):
        samples = np.ascontiguousarray(samples, dtype=np.int16)
        if samples.ndim != 1:
            raise ValueError("Audio filters require a one-dimensional array")
        output = np.empty_like(samples)
        core(samples, output, len(samples))
        return output

    return filter_pcm


class Transcriber:
    def __init__(self, model_path):
        from vosk import KaldiRecognizer, Model, SetLogLevel

        SetLogLevel(-1)
        self.recognizer_type = KaldiRecognizer
        self.model = Model(str(model_path))

    def __call__(self, samples):
        recognizer = self.recognizer_type(self.model, SAMPLE_RATE)
        # One clip per recognizer. Collect accepted segments and final tail.
        raw = np.asarray(samples, dtype="<i2").tobytes()
        words = []
        for start in range(0, len(raw), 8000):
            if recognizer.AcceptWaveform(raw[start : start + 8000]):
                words.append(json.loads(recognizer.Result())["text"])
        words.append(json.loads(recognizer.FinalResult())["text"])
        return " ".join(text for text in words if text)


def write_wav(path, samples):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(SAMPLE_RATE)
        file.writeframes(np.asarray(samples, dtype="<i2").tobytes())
