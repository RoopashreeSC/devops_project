import librosa
import numpy as np


def extract_features(audio_path, word_count=None):

    y, sr = librosa.load(audio_path, sr=None)

    duration = librosa.get_duration(y=y, sr=sr)

    features = {}

    # -----------------------
    # Silence detection
    # -----------------------

    intervals = librosa.effects.split(y, top_db=20)

    speech_durations = []
    pause_durations = []

    for i in range(len(intervals)):
        start, end = intervals[i]
        speech_durations.append((end - start) / sr)

        if i < len(intervals)-1:
            pause = (intervals[i+1][0] - end) / sr
            pause_durations.append(pause)

    total_speech_time = np.sum(speech_durations)

    features["avg_pause_duration"] = np.mean(pause_durations) if pause_durations else 0
    features["pause_frequency"] = len(pause_durations) / duration

    if word_count:
        features["speech_rate"] = word_count / (duration/60)
        features["articulation_rate"] = word_count / (total_speech_time/60)

    # -----------------------
    # Pitch using PYIN
    # -----------------------

    f0, voiced_flag, voiced_prob = librosa.pyin(
        y,
        fmin=librosa.note_to_hz("C2"),
        fmax=librosa.note_to_hz("C7")
    )

    f0_clean = f0[~np.isnan(f0)]

    if len(f0_clean) > 0:
        features["mean_pitch"] = np.mean(f0_clean)
        features["pitch_std"] = np.std(f0_clean)
        features["pitch_range"] = np.max(f0_clean) - np.min(f0_clean)
        features["pitch_median"] = np.median(f0_clean)
    else:
        features["mean_pitch"] = 0
        features["pitch_std"] = 0
        features["pitch_range"] = 0
        features["pitch_median"] = 0

    # -----------------------
    # Energy
    # -----------------------

    rms = librosa.feature.rms(y=y)[0]

    features["rms_mean"] = np.mean(rms)
    features["rms_std"] = np.std(rms)
    features["rms_max"] = np.max(rms)

    # -----------------------
    # Spectral Features
    # -----------------------

    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
    bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)[0]
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)[0]
    flatness = librosa.feature.spectral_flatness(y=y)[0]

    features["spectral_centroid"] = np.mean(centroid)
    features["spectral_bandwidth"] = np.mean(bandwidth)
    features["spectral_rolloff"] = np.mean(rolloff)
    features["spectral_flatness"] = np.mean(flatness)

    # -----------------------
    # Zero Crossing Rate
    # -----------------------

    zcr = librosa.feature.zero_crossing_rate(y)[0]
    features["zcr"] = np.mean(zcr)

    # -----------------------
    # MFCC
    # -----------------------

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)

    for i in range(13):
        features[f"mfcc_{i+1}"] = np.mean(mfcc[i])

    return features


##################################################

import whisper

# Load model (do this once)
model = whisper.load_model("base")

def get_word_count(audio_path):
    result = model.transcribe(audio_path)
    text = result["text"]

    word_count = len(text.strip().split())

    return word_count, text


####################################################

import pandas as pd
import os

results = []
folder_path,file = input().split()
file_path = os.path.join(folder_path, file)
print(f"Processing: {file}")
try:
    result = model.transcribe(file_path)
    text = result["text"]

    word_count = len(text.strip().split())

    features = extract_features(file_path, word_count)
    features = {k: float(v) for k, v in features.items()}

    features["file_name"] = file
    features["word_count"] = word_count

    results.append(features)

except Exception as e:
    print(f"Error processing {file}: {e}")
