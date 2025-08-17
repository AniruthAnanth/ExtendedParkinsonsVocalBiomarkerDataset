import numpy as np
import os
import librosa
import nolds
import pyrpde
from tqdm import tqdm
import warnings

warnings.filterwarnings("ignore")

columns = [
    "name",
    "MDVP:Fo(Hz)",
    "MDVP:Fhi(Hz)",
    "MDVP:Flo(Hz)",
    "MDVP:Jitter(%)",
    "MDVP:Jitter(Abs)",
    "MDVP:RAP",
    "MDVP:PPQ",
    "Jitter:DDP",
    "MDVP:Shimmer",
    "MDVP:Shimmer(dB)",
    "Shimmer:APQ3",
    "Shimmer:APQ5",
    "MDVP:APQ",
    "Shimmer:DDA",
    "NHR",
    "HNR",
    "RPDE",
    "DFA",
    "spread1",
    "spread2",
    "D2",
    "PPE"
]

def extract_features(file_path):
    pbar = tqdm(total=10, desc="Extract Features", leave=False)

    # Load audio file (mono)
    pbar.set_description("Loading audio")
    y, sr = librosa.load(file_path, sr=None, mono=True)
    pbar.update(1)

    # Fundamental frequency (F0) and related features
    pbar.set_description("Fundamental frequency")
    f0, voiced_flag, voiced_probs = librosa.pyin(y, fmin=50, fmax=500, sr=sr)
    f0 = f0[~np.isnan(f0)]
    mdvp_fo = np.mean(f0) if len(f0) > 0 else 0
    mdvp_fhi = np.max(f0) if len(f0) > 0 else 0
    mdvp_flo = np.min(f0) if len(f0) > 0 else 0
    pbar.update(1)

    # Jitter features
    pbar.set_description("Jitter features")
    diff_f0 = np.abs(np.diff(f0))
    jitter_percent = (np.mean(diff_f0) / mdvp_fo) * 100 if mdvp_fo > 0 else 0
    jitter_abs = np.mean(diff_f0) if len(diff_f0) > 0 else 0
    rap = np.mean(np.abs(f0[2:] - (f0[1:-1] + f0[:-2]) / 2)) / mdvp_fo if len(f0) > 2 and mdvp_fo > 0 else 0
    ppq = np.mean(np.abs(f0[4:] - (f0[1:-3] + f0[2:-2] + f0[3:-1]) / 3)) / mdvp_fo if len(f0) > 4 and mdvp_fo > 0 else 0
    ddp = 3 * rap
    pbar.update(1)

    # Shimmer features (amplitude perturbation)
    pbar.set_description("Shimmer features")
    frame_length = int(0.03 * sr)
    hop_length = int(0.015 * sr)
    frames = librosa.util.frame(y, frame_length=frame_length, hop_length=hop_length)
    amp = np.max(np.abs(frames), axis=0)
    diff_amp = np.abs(np.diff(amp))
    shimmer = (np.mean(diff_amp) / np.mean(amp)) if np.mean(amp) > 0 else 0
    shimmer_db = 20 * np.log10(np.mean(diff_amp) / np.mean(amp)) if np.mean(amp) > 0 else 0
    apq3 = np.mean([np.mean(np.abs(amp[i:i+3] - np.mean(amp[i:i+3]))) for i in range(len(amp)-2)]) / np.mean(amp) if len(amp) > 3 and np.mean(amp) > 0 else 0
    apq5 = np.mean([np.mean(np.abs(amp[i:i+5] - np.mean(amp[i:i+5]))) for i in range(len(amp)-4)]) / np.mean(amp) if len(amp) > 5 and np.mean(amp) > 0 else 0
    apq = np.mean([np.mean(np.abs(amp[i:i+11] - np.mean(amp[i:i+11]))) for i in range(len(amp)-10)]) / np.mean(amp) if len(amp) > 11 and np.mean(amp) > 0 else 0
    dda = np.mean([np.abs(amp[i] - amp[i+1]) + np.abs(amp[i+1] - amp[i+2]) + np.abs(amp[i+2] - amp[i]) for i in range(len(amp)-2)]) / (3 * (len(amp)-2)) if len(amp) > 2 else 0
    pbar.update(1)

    # NHR and HNR
    pbar.set_description("NHR & HNR")
    S, phase = librosa.magphase(librosa.stft(y))
    harmonic = librosa.effects.harmonic(y)
    percussive = librosa.effects.percussive(y)
    nhr = np.sum(np.abs(percussive)) / (np.sum(np.abs(harmonic)) + 1e-6)
    hnr = 10 * np.log10(np.sum(harmonic ** 2) / (np.sum(percussive ** 2) + 1e-6))
    pbar.update(1)

    # RPDE & DFA
    pbar.set_description("RPDE")
    rpde, _ = pyrpde.rpde(y)
    pbar.update(1)

    pbar.set_description("DFA")
    dfa = nolds.dfa(y)
    pbar.update(1)

    # Spectral skewness and kurtosis for spread1 & spread2
    pbar.set_description("Spectral features")
    S_mag = np.abs(librosa.stft(y))
    freqs = librosa.fft_frequencies(sr=sr)
    S_mean = np.mean(S_mag, axis=1)
    centroid = np.sum(S_mean * freqs) / np.sum(S_mean)
    bandwidth = np.sqrt(np.sum(((freqs - centroid)**2) * S_mean) / np.sum(S_mean))
    spread1 = np.sum(((freqs - centroid)**3) * S_mean) / np.sum(S_mean) / (bandwidth**3 + 1e-6)
    spread2 = np.sum(((freqs - centroid)**4) * S_mean) / np.sum(S_mean) / (bandwidth**4 + 1e-6) - 3
    pbar.update(1)

    # PPE: Pitch Period Entropy
    pbar.set_description("Pitch period entropy")
    T = 1.0 / (f0 + 1e-6)
    ppe = nolds.sampen(T)
    pbar.update(1)

    # D2: Correlation dimension
    pbar.set_description("Correlation dimension")
    # subsample y to limit number of points for faster corr_dim
    max_points = 5000
    if len(y) > max_points:
        idx = np.linspace(0, len(y) - 1, max_points).astype(int)
        y_d2 = y[idx]
    else:
        y_d2 = y
    d2 = nolds.corr_dim(y_d2, emb_dim=5)
    pbar.update(1)

    pbar.close()

    features = [
        file_path,
        mdvp_fo,
        mdvp_fhi,
        mdvp_flo,
        jitter_percent,
        jitter_abs,
        rap,
        ppq,
        ddp,
        shimmer,
        shimmer_db,
        apq3,
        apq5,
        apq,
        dda,
        nhr,
        hnr,
        rpde,
        dfa,
        spread1,
        spread2,
        d2,
        ppe
    ]


    features = {
        columns[i] : features[i] for i in range(len(columns))
    }

    return features

