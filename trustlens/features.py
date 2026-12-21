
import io
import numpy as np
import soundfile as sf

from scipy.signal import resample_poly
from scipy.fft import dct
from math import gcd

from config import SAMPLE_RATE, CLIP_SECONDS, N_MFCC


# Same feature names and feature count as the previous version
FEATURE_NAMES = (
    [f"MFCC_{i+1}_mean" for i in range(N_MFCC)]
    + [f"MFCC_{i+1}_std" for i in range(N_MFCC)]
    + [
        "Centroid_mean",
        "Centroid_std",
        "Bandwidth_mean",
        "Bandwidth_std",
        "Rolloff_mean",
        "Rolloff_std",
        "ZCR_mean",
        "ZCR_std",
        "RMS_mean",
        "RMS_std"
    ]
)


def load_audio(source):

    y, sr = sf.read(source)

    # Convert stereo to mono
    if y.ndim > 1:
        y = np.mean(y, axis=1)

    y = np.asarray(y, dtype=np.float32)

    # Resample audio
    if sr != SAMPLE_RATE:

        common = gcd(int(sr), int(SAMPLE_RATE))

        y = resample_poly(
            y,
            SAMPLE_RATE // common,
            sr // common
        )

        sr = SAMPLE_RATE

    # Limit duration
    max_samples = int(SAMPLE_RATE * CLIP_SECONDS)
    y = y[:max_samples]

    if len(y) < SAMPLE_RATE // 2:
        raise ValueError("Audio is empty or too short.")

    y = np.nan_to_num(y)

    return y.astype(np.float32), sr


def extract_features(y, sr):

    # Frame settings
    frame_length = 2048
    hop_length = 512

    # Create audio frames
    if len(y) < frame_length:
        y = np.pad(y, (0, frame_length - len(y)))

    frames = np.lib.stride_tricks.sliding_window_view(
        y,
        frame_length
    )[::hop_length]

    # Apply Hann window
    window = np.hanning(frame_length)
    frames = frames * window

    # Power spectrum
    spectrum = np.abs(np.fft.rfft(frames, axis=1)) ** 2

    # Frequency values
    frequencies = np.fft.rfftfreq(
        frame_length,
        d=1.0 / sr
    )

    # MFCC calculation using mel filter bank
    def hz_to_mel(freq):
        return 2595 * np.log10(1 + freq / 700)

    def mel_to_hz(mel):
        return 700 * (10 ** (mel / 2595) - 1)

    mel_points = np.linspace(
        hz_to_mel(0),
        hz_to_mel(sr / 2),
        40
    )

    hz_points = mel_to_hz(mel_points)

    bins = np.floor(
        (frame_length + 1) * hz_points / sr
    ).astype(int)

    filter_bank = np.zeros((40, len(frequencies)))

    for m in range(1, 39):

        left = bins[m - 1]
        center = bins[m]
        right = bins[m + 1]

        for k in range(left, center):
            if center > left:
                filter_bank[m - 1, k] = (
                    (k - left) / (center - left)
                )

        for k in range(center, right):
            if right > center:
                filter_bank[m - 1, k] = (
                    (right - k) / (right - center)
                )

    mel_energy = np.dot(spectrum, filter_bank.T)

    log_mel = 10 * np.log10(
        np.maximum(mel_energy, 1e-10)
    )

    mfcc = dct(
        log_mel,
        type=2,
        axis=1,
        norm="ortho"
    )[:, :N_MFCC]

    # Spectral centroid
    magnitude = np.sqrt(spectrum)

    denominator = np.sum(magnitude, axis=1) + 1e-10

    centroid = np.sum(
        magnitude * frequencies,
        axis=1
    ) / denominator

    # Spectral bandwidth
    bandwidth = np.sqrt(
        np.sum(
            magnitude * (frequencies - centroid[:, None]) ** 2,
            axis=1
        ) / denominator
    )

    # Spectral rolloff (85%)
    cumulative = np.cumsum(spectrum, axis=1)

    threshold = 0.85 * cumulative[:, -1]

    rolloff_indices = np.argmax(
        cumulative >= threshold[:, None],
        axis=1
    )

    rolloff = frequencies[rolloff_indices]

    # Zero crossing rate
    zcr = np.mean(
        np.abs(
            np.diff(np.signbit(frames), axis=1)
        ),
        axis=1
    )

    # RMS energy
    rms = np.sqrt(
        np.mean(frames ** 2, axis=1)
    )

    # Combine features
    features = np.concatenate([
        np.mean(mfcc, axis=0),
        np.std(mfcc, axis=0),
        [
            np.mean(centroid),
            np.std(centroid),
            np.mean(bandwidth),
            np.std(bandwidth),
            np.mean(rolloff),
            np.std(rolloff),
            np.mean(zcr),
            np.std(zcr),
            np.mean(rms),
            np.std(rms)
        ]
    ])

    if not np.isfinite(features).all():
        raise ValueError("Invalid audio features.")

    if len(features) != len(FEATURE_NAMES):
        raise ValueError("Feature count mismatch.")

    return features.astype(np.float32)


def extract_from_file(file_path):

    y, sr = load_audio(str(file_path))

    return extract_features(y, sr)


def extract_from_bytes(file_bytes):

    audio_buffer = io.BytesIO(file_bytes)

    y, sr = load_audio(audio_buffer)

    return extract_features(y, sr)
# ============================================================
# TRUSTLENS 2.0 - AUDIO FORENSIC INTELLIGENCE
# Added forensic analysis functions.
# Existing trained-model feature extraction is preserved.
# ============================================================

def analyze_audio_forensics(audio_bytes, window_seconds=0.5):
    """
    Performs audio forensic screening:
    - Frame-wise MFCC analysis
    - Spectral centroid and bandwidth
    - Spectral flatness irregularity
    - Background-noise indicators
    - Audio anomaly timestamps
    - Waveform and spectrogram data

    These are heuristic screening indicators, not proof
    of synthetic audio or deepfake manipulation.
    """

    import librosa
    import scipy
    from scipy.signal import find_peaks

    audio_buffer = io.BytesIO(audio_bytes)

    y, sr = sf.read(audio_buffer)

    # Convert stereo to mono
    if y.ndim > 1:
        y = np.mean(y, axis=1)

    y = np.asarray(y, dtype=np.float32)
    y = np.nan_to_num(y)

    # Resample to project's sample rate
    if sr != SAMPLE_RATE:
        common = gcd(int(sr), int(SAMPLE_RATE))
        y = resample_poly(
            y,
            SAMPLE_RATE // common,
            sr // common
        )
        sr = SAMPLE_RATE

    if len(y) < int(sr * 0.5):
        raise ValueError("Audio must contain at least 0.5 seconds.")

    duration = len(y) / sr

    # Frame/window configuration
    frame_length = int(sr * window_seconds)
    hop_length = max(1, frame_length // 2)

    if len(y) < frame_length:
        y = np.pad(y, (0, frame_length - len(y)))

    frames = np.lib.stride_tricks.sliding_window_view(
        y,
        frame_length
    )[::hop_length]

    window = np.hanning(frame_length)
    windowed_frames = frames * window

    # RMS energy
    rms = np.sqrt(
        np.mean(windowed_frames ** 2, axis=1) + 1e-10
    )

    # Zero crossing rate
    zcr = np.mean(
        np.abs(
            np.diff(
                np.signbit(windowed_frames),
                axis=1
            )
        ),
        axis=1
    )

    # FFT and spectrum
    spectrum = np.abs(
        np.fft.rfft(windowed_frames, axis=1)
    )

    power_spectrum = spectrum ** 2

    frequencies = np.fft.rfftfreq(
        frame_length,
        d=1.0 / sr
    )

    magnitude_sum = np.sum(spectrum, axis=1) + 1e-10

    # Spectral centroid
    centroid = np.sum(
        spectrum * frequencies,
        axis=1
    ) / magnitude_sum

    # Spectral bandwidth
    bandwidth = np.sqrt(
        np.sum(
            spectrum * (frequencies - centroid[:, None]) ** 2,
            axis=1
        ) / magnitude_sum
    )

    # Spectral flatness
    geometric_mean = np.exp(
        np.mean(np.log(spectrum + 1e-10), axis=1)
    )

    arithmetic_mean = np.mean(
        spectrum + 1e-10,
        axis=1
    )

    spectral_flatness = (
        geometric_mean / arithmetic_mean
    )

    # Frame-wise MFCC
    mfcc = librosa.feature.mfcc(
        y=y,
        sr=sr,
        n_mfcc=N_MFCC,
        n_fft=2048,
        hop_length=512
    )

    # Time values for each frame
    timestamps = (
        np.arange(len(rms)) * hop_length / sr
    )

    # Robust anomaly detection using median and MAD
    median_rms = float(np.median(rms))

    mad_rms = float(
        np.median(np.abs(rms - median_rms))
    )

    robust_scale = max(
        1.4826 * mad_rms,
        float(np.std(rms)) * 0.25,
        1e-6
    )

    rms_anomaly_score = (
        np.abs(rms - median_rms) / robust_scale
    )

    # Spectral flatness deviation
    flatness_median = float(
        np.median(spectral_flatness)
    )

    flatness_mad = float(
        np.median(
            np.abs(spectral_flatness - flatness_median)
        )
    )

    flatness_scale = max(
        1.4826 * flatness_mad,
        float(np.std(spectral_flatness)) * 0.25,
        1e-6
    )

    flatness_anomaly_score = (
        np.abs(spectral_flatness - flatness_median)
        / flatness_scale
    )

    # Combine indicators
    anomaly_score = (
        0.60 * np.clip(rms_anomaly_score / 4.0, 0, 1)
        + 0.40 * np.clip(
            flatness_anomaly_score / 4.0,
            0,
            1
        )
    )

    anomaly_threshold = 0.75

    suspicious_indices = np.where(
        anomaly_score >= anomaly_threshold
    )[0].tolist()

    suspicious_segments = []

    if suspicious_indices:
        groups = [[suspicious_indices[0]]]

        for idx in suspicious_indices[1:]:
            if idx <= groups[-1][-1] + 1:
                groups[-1].append(idx)
            else:
                groups.append([idx])

        for group in groups:
            start_time = float(timestamps[group[0]])

            end_time = min(
                duration,
                float(
                    timestamps[group[-1]]
                    + window_seconds
                )
            )

            suspicious_segments.append({
                "start_sec": round(start_time, 2),
                "end_sec": round(end_time, 2),
                "peak_anomaly_score": round(
                    float(np.max(anomaly_score[group])),
                    3
                )
            })

    # Background-noise indicator:
    # lower-energy windows are used as a rough proxy.
    low_energy_threshold = float(
        np.percentile(rms, 20)
    )

    low_energy_frames = rms <= low_energy_threshold

    background_noise_estimate = float(
        np.mean(rms[low_energy_frames])
    ) if np.any(low_energy_frames) else 0.0

    # Frame-level results
    frame_results = []

    for i in range(len(timestamps)):
        frame_results.append({
            "timestamp_sec": round(
                float(timestamps[i]), 2
            ),
            "rms_energy": round(float(rms[i]), 6),
            "spectral_centroid": round(
                float(centroid[i]), 2
            ),
            "spectral_bandwidth": round(
                float(bandwidth[i]), 2
            ),
            "spectral_flatness": round(
                float(spectral_flatness[i]), 6
            ),
            "zcr": round(float(zcr[i]), 6),
            "anomaly_score": round(
                float(anomaly_score[i]), 3
            )
        })

    # Spectrogram data for dashboard visualization
    spectrogram = librosa.amplitude_to_db(
        np.abs(
            librosa.stft(
                y,
                n_fft=2048,
                hop_length=512
            )
        ),
        ref=np.max
    )

    return {
        "available": True,
        "sample_rate": int(sr),
        "duration_sec": round(duration, 2),

        "mfcc": mfcc.tolist(),

        "timestamps": timestamps.tolist(),
        "rms_energy": rms.tolist(),
        "spectral_centroid": centroid.tolist(),
        "spectral_bandwidth": bandwidth.tolist(),
        "spectral_flatness": spectral_flatness.tolist(),
        "zero_crossing_rate": zcr.tolist(),

        "anomaly_scores": anomaly_score.tolist(),
        "suspicious_segments": suspicious_segments,

        "background_noise_estimate": round(
            background_noise_estimate,
            6
        ),

        "frame_results": frame_results,

        "waveform": y.tolist(),

        "spectrogram": spectrogram.tolist(),

        "spectrogram_times": librosa.frames_to_time(
            np.arange(spectrogram.shape[1]),
            sr=sr,
            hop_length=512
        ).tolist(),

        "spectrogram_frequencies": librosa.fft_frequencies(
            sr=sr,
            n_fft=2048
        ).tolist(),

        "notes": [
            "MFCC and spectral features were extracted.",
            "Spectral flatness and energy deviations were screened.",
            "Low-energy regions are rough background-noise indicators.",
            "Anomaly timestamps are heuristic candidates.",
            "Human review is required."
        ]
    }