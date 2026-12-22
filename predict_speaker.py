# import os
# import tempfile
# import joblib
# import librosa
# import numpy as np
# import pandas as pd

# from pathlib import Path

# # =====================================
# # 1. Import preprocessing function
# # =====================================

# from preprocessing import clean_and_process_audio


# # =====================================
# # 2. Configuration
# # =====================================

# SAMPLE_RATE = 22050
# N_MFCC = 13


# # =====================================
# # 3. Load Saved Models
# # =====================================

# knn_model = joblib.load("knn_model.pkl")
# svm_model = joblib.load("svm_model.pkl")
# kmeans_model = joblib.load("kmeans_model.pkl")

# cluster_mapping = joblib.load("cluster_mapping.pkl")

# scaler = joblib.load("scaler.pkl")
# imputer = joblib.load("imputer.pkl")

# feature_columns = joblib.load("feature_columns.pkl")


# # =====================================
# # 4. Extract Features
# # =====================================

# def extract_features(file_path):

#     y, sr = librosa.load(
#         file_path,
#         sr=SAMPLE_RATE,
#         mono=True
#     )

#     features = {}

#     # MFCC Features
#     mfcc = librosa.feature.mfcc(
#         y=y,
#         sr=sr,
#         n_mfcc=N_MFCC
#     )

#     for i in range(N_MFCC):
#         features[f"mfcc_{i+1}_mean"] = np.mean(mfcc[i])
#         features[f"mfcc_{i+1}_std"] = np.std(mfcc[i])

#     # Chroma
#     chroma = librosa.feature.chroma_stft(y=y, sr=sr)

#     features["chroma_mean"] = np.mean(chroma)
#     features["chroma_std"] = np.std(chroma)

#     # Spectral Centroid
#     centroid = librosa.feature.spectral_centroid(y=y, sr=sr)

#     features["centroid_mean"] = np.mean(centroid)
#     features["centroid_std"] = np.std(centroid)

#     # Spectral Bandwidth
#     bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)

#     features["bandwidth_mean"] = np.mean(bandwidth)
#     features["bandwidth_std"] = np.std(bandwidth)

#     # Spectral Rolloff
#     rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)

#     features["rolloff_mean"] = np.mean(rolloff)
#     features["rolloff_std"] = np.std(rolloff)

#     # Zero Crossing Rate
#     zcr = librosa.feature.zero_crossing_rate(y)

#     features["zcr_mean"] = np.mean(zcr)
#     features["zcr_std"] = np.std(zcr)

#     # RMS Energy
#     rms = librosa.feature.rms(y=y)

#     features["rms_mean"] = np.mean(rms)
#     features["rms_std"] = np.std(rms)

#     return features


# # =====================================
# # 5. Predict Speaker
# # =====================================

# def predict_speaker(audio_file):

#     audio_file = Path(audio_file)

#     if not audio_file.exists():
#         print("Audio file not found!")
#         return

#     print("\nStarting speaker recognition...")

#     # Create temporary directory
#     with tempfile.TemporaryDirectory() as temp_dir:

#         # Preprocess original audio
#         success = clean_and_process_audio(
#             str(audio_file),
#             temp_dir,
#             audio_file.name
#         )

#         if not success:
#             print("Audio preprocessing failed!")
#             return

#         processed_file = Path(temp_dir) / audio_file.name

#         # Extract features
#         features = extract_features(processed_file)

#         # Convert to DataFrame
#         df = pd.DataFrame([features])

#         # Keep the same feature order used during training
#         df = df.reindex(columns=feature_columns)

#         # Handle missing values
#         X = imputer.transform(df)

#         # Apply saved scaler
#         X = scaler.transform(X)

#         # =================================
#         # KNN Prediction
#         # =================================

#         knn_prediction = knn_model.predict(X)[0]

#         # =================================
#         # SVM Prediction
#         # =================================

#         svm_prediction = svm_model.predict(X)[0]

#         # =================================
#         # KMeans Prediction
#         # =================================

#         cluster = kmeans_model.predict(X)[0]

#         kmeans_prediction = cluster_mapping.get(
#             cluster,
#             "Unknown"
#         )

#         # =================================
#         # Display Results
#         # =================================

#         print("\n" + "=" * 40)
#         print("SPEAKER RECOGNITION RESULTS")
#         print("=" * 40)

#         print("KNN Prediction:", knn_prediction)
#         print("SVM Prediction:", svm_prediction)
#         print("KMeans Prediction:", kmeans_prediction)

#         print("=" * 40)


# # =====================================
# # 6. Run Program
# # =====================================

# if __name__ == "__main__":

#     audio_path = input(
#         "Enter original audio file path: "
#     )

#     predict_speaker(audio_path)
import tempfile
import joblib
import librosa
import numpy as np
import pandas as pd
import re

from pathlib import Path
from preprocessing import clean_and_process_audio


# =====================================
# 1. Configuration
# =====================================

SAMPLE_RATE = 22050
N_MFCC = 13

ORIGINAL_DATA_DIR = Path("./50_speakers_audio_data")


# =====================================
# 2. Load Saved Models
# =====================================

knn_model = joblib.load("knn_model.pkl")
svm_model = joblib.load("svm_model.pkl")
kmeans_model = joblib.load("kmeans_model.pkl")

cluster_mapping = joblib.load("cluster_mapping.pkl")

scaler = joblib.load("scaler.pkl")
imputer = joblib.load("imputer.pkl")

feature_columns = joblib.load("feature_columns.pkl")


# =====================================
# 3. Normalize Speaker Name
# =====================================

def normalize_speaker(name):

    return re.sub(
        r"^Speaker_?(\d+)$",
        r"Speaker_\1",
        str(name)
    )


# =====================================
# 4. Extract Features
# =====================================

def extract_features(file_path):

    y, sr = librosa.load(
        file_path,
        sr=SAMPLE_RATE,
        mono=True
    )

    features = {}

    mfcc = librosa.feature.mfcc(
        y=y, sr=sr, n_mfcc=N_MFCC
    )

    for i in range(N_MFCC):
        features[f"mfcc_{i+1}_mean"] = np.mean(mfcc[i])
        features[f"mfcc_{i+1}_std"] = np.std(mfcc[i])

    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    features["chroma_mean"] = np.mean(chroma)
    features["chroma_std"] = np.std(chroma)

    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
    features["centroid_mean"] = np.mean(centroid)
    features["centroid_std"] = np.std(centroid)

    bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)
    features["bandwidth_mean"] = np.mean(bandwidth)
    features["bandwidth_std"] = np.std(bandwidth)

    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
    features["rolloff_mean"] = np.mean(rolloff)
    features["rolloff_std"] = np.std(rolloff)

    zcr = librosa.feature.zero_crossing_rate(y)
    features["zcr_mean"] = np.mean(zcr)
    features["zcr_std"] = np.std(zcr)

    rms = librosa.feature.rms(y=y)
    features["rms_mean"] = np.mean(rms)
    features["rms_std"] = np.std(rms)

    return features


# =====================================
# 5. Find Original Audio
# =====================================

def find_original_audio(filename, speaker):

    target_speaker = normalize_speaker(speaker)

    matches = []

    for file in ORIGINAL_DATA_DIR.rglob(filename):

        if not file.is_file():
            continue

        if normalize_speaker(file.parent.name) == target_speaker:
            matches.append(file)

    if len(matches) == 1:
        return matches[0]

    if len(matches) > 1:
        print("Multiple matching audio files found!")
        return None

    print("Original audio file not found!")
    return None


# =====================================
# 6. Predict Speaker
# =====================================

def predict_speaker(audio_file, actual_speaker):

    print("\nStarting speaker recognition...")

    with tempfile.TemporaryDirectory() as temp_dir:

        success = clean_and_process_audio(
            str(audio_file),
            temp_dir,
            audio_file.name
        )

        if not success:
            print("Audio preprocessing failed!")
            return

        processed_file = Path(temp_dir) / audio_file.name

        features = extract_features(processed_file)

        df = pd.DataFrame([features])
        df = df.reindex(columns=feature_columns)

        X = imputer.transform(df)
        X = scaler.transform(X)

        # KNN
        knn_prediction = knn_model.predict(X)[0]

        # SVM
        svm_prediction = svm_model.predict(X)[0]

        # KMeans
        cluster = kmeans_model.predict(X)[0]

        kmeans_prediction = cluster_mapping.get(
            cluster,
            "Unknown"
        )

        # Results
        print("\n" + "=" * 45)
        print("SPEAKER RECOGNITION RESULTS")
        print("=" * 45)

        print("Actual Speaker:", actual_speaker)
        print("KNN Prediction:", knn_prediction)
        print("SVM Prediction:", svm_prediction)
        print("KMeans Prediction:", kmeans_prediction)

        print("=" * 45)

        print("\nPrediction Evaluation:")

        print(
            "KNN Correct:",
            normalize_speaker(knn_prediction)
            == normalize_speaker(actual_speaker)
        )

        print(
            "SVM Correct:",
            normalize_speaker(svm_prediction)
            == normalize_speaker(actual_speaker)
        )

        print(
            "KMeans Correct:",
            normalize_speaker(kmeans_prediction)
            == normalize_speaker(actual_speaker)
        )


# =====================================
# 7. Run Program
# =====================================

if __name__ == "__main__":

    metadata = pd.read_csv("test_metadata.csv")

    print("\nAvailable Test Audio Files:\n")

    for index, row in metadata.iterrows():

        print(
            index,
            "| Speaker:",
            row["label"],
            "| File:",
            row["filename"]
        )

    choice = int(input("\nEnter file number: "))

    if choice < 0 or choice >= len(metadata):

        print("Invalid selection!")

    else:

        selected = metadata.iloc[choice]

        audio_path = find_original_audio(
            selected["filename"],
            selected["label"]
        )

        if audio_path is not None:

            print("\nSelected file:", audio_path)

            predict_speaker(
                audio_path,
                selected["label"]
            )