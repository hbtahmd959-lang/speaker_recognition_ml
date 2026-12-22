import os
import librosa
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm

# =====================================
# 1. Configuration
# =====================================

PROCESSED_DIR = "./processed_dataset"
OUTPUT_FILE = "./features.csv"

SAMPLE_RATE = 22050
N_MFCC = 13


# =====================================
# 2. Extract Features
# =====================================

def extract_features(file_path):

    try:

        # Load audio

        y, sr = librosa.load(
            file_path,
            sr=SAMPLE_RATE,
            mono=True
        )

        if len(y) == 0:
            return None

        features = {}

        # -----------------------------
        # MFCC Features
        # -----------------------------

        mfcc = librosa.feature.mfcc(
            y=y,
            sr=sr,
            n_mfcc=N_MFCC
        )

        for i in range(N_MFCC):

            features[f"mfcc_{i+1}_mean"] = np.mean(mfcc[i])

            features[f"mfcc_{i+1}_std"] = np.std(mfcc[i])

        # -----------------------------
        # Chroma Features
        # -----------------------------

        chroma = librosa.feature.chroma_stft(
            y=y,
            sr=sr
        )

        features["chroma_mean"] = np.mean(chroma)
        features["chroma_std"] = np.std(chroma)

        # -----------------------------
        # Spectral Centroid
        # -----------------------------

        centroid = librosa.feature.spectral_centroid(
            y=y,
            sr=sr
        )

        features["spectral_centroid_mean"] = np.mean(centroid)
        features["spectral_centroid_std"] = np.std(centroid)

        # -----------------------------
        # Spectral Bandwidth
        # -----------------------------

        bandwidth = librosa.feature.spectral_bandwidth(
            y=y,
            sr=sr
        )

        features["spectral_bandwidth_mean"] = np.mean(bandwidth)
        features["spectral_bandwidth_std"] = np.std(bandwidth)

        # -----------------------------
        # Spectral Rolloff
        # -----------------------------

        rolloff = librosa.feature.spectral_rolloff(
            y=y,
            sr=sr
        )

        features["spectral_rolloff_mean"] = np.mean(rolloff)
        features["spectral_rolloff_std"] = np.std(rolloff)

        # -----------------------------
        # Zero Crossing Rate
        # -----------------------------

        zcr = librosa.feature.zero_crossing_rate(y)

        features["zcr_mean"] = np.mean(zcr)
        features["zcr_std"] = np.std(zcr)

        # -----------------------------
        # RMS Energy
        # -----------------------------

        rms = librosa.feature.rms(y=y)

        features["rms_mean"] = np.mean(rms)
        features["rms_std"] = np.std(rms)

        return features

    except Exception as e:

        print(f"Error extracting {file_path}: {e}")

        return None


# =====================================
# 3. Main Pipeline
# =====================================

def main():

    dataset_path = Path(PROCESSED_DIR)

    if not dataset_path.exists():

        print("Dataset directory not found!")

        return

    # Find all WAV files

    audio_files = list(
        dataset_path.rglob("*.wav")
    )

    print(f"Found {len(audio_files)} audio files.")

    all_features = []

    # Process every audio file

    for file_path in tqdm(
        audio_files,
        desc="Extracting Features"
    ):

        # Get speaker name from parent folder

        speaker_name = file_path.parent.name

        # Extract audio features

        features = extract_features(
            str(file_path)
        )

        if features is None:
            continue

        # Add metadata

        features["filename"] = file_path.name

        features["label"] = speaker_name

        all_features.append(features)

    # =====================================
    # 4. Save Features
    # =====================================

    if not all_features:

        print("No features extracted!")

        return

    df = pd.DataFrame(all_features)

    # Save CSV file

    df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\nFeature Extraction Completed!")

    print(f"Total samples: {len(df)}")

    print(f"Total speakers: {df['label'].nunique()}")

    print("\nSpeaker distribution:")

    print(df["label"].value_counts())

    print(f"\nSaved to: {OUTPUT_FILE}")


# =====================================
# 5. Run
# =====================================

if __name__ == "__main__":

    main()