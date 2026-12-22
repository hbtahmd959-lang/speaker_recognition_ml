# import os
# import librosa
# import soundfile as sf
# import numpy as np
# from tqdm import tqdm
# from pathlib import Path
# import tempfile
# from pathlib import Path

# def preprocess_for_prediction(audio_path, temp_dir):
#     """
#     Apply the same preprocessing pipeline to dataset
#     and external audio files.
#     Always save the processed audio as WAV.
#     """

#     audio_path = Path(audio_path)

#     output_dir = Path(temp_dir) / "processed"
#     output_dir.mkdir(parents=True, exist_ok=True)

#     # Always use WAV as the output format
#     output_filename = audio_path.stem + "_processed.wav"

#     success = clean_and_process_audio(
#         str(audio_path),
#         str(output_dir),
#         output_filename
#     )

#     if not success:
#         raise ValueError(
#             "Audio preprocessing failed. "
#             "Check the audio duration or file format."
#         )

#     processed_path = output_dir / output_filename

#     if not processed_path.exists():
#         raise FileNotFoundError(
#             "Processed audio file was not created."
#         )

#     return str(processed_path)

# # def preprocess_for_prediction(audio_path, temp_dir):

# #     from preprocessing import clean_and_process_audio

# #     audio_path = Path(audio_path)

# #     output_dir = Path(temp_dir) / "processed"
# #     output_dir.mkdir(parents=True, exist_ok=True)

# #     output_filename = audio_path.stem + "_processed.wav"

# #     success = clean_and_process_audio(
# #         str(audio_path),
# #         str(output_dir),
# #         output_filename
# #     )

# #     if not success:
# #         raise ValueError("Audio preprocessing failed.")

# #     processed_path = output_dir / output_filename

# #     if not processed_path.exists():
# #         raise FileNotFoundError("Processed audio was not created.")

# #     return str(processed_path)

# # ==============================
# # 1. Main Configuration
# # ==============================

# INPUT_DIR = "./50_speakers_audio_data"
# OUTPUT_DIR = "./processed_dataset"

# TARGET_SR = 22050

# CHUNK_LENGTH = None
# OVERLAP = 1.0


# # ==============================
# # 2. Create Directory
# # ==============================

# def ensure_dir(directory):
#     os.makedirs(directory, exist_ok=True)


# # ==============================
# # 3. Audio Preprocessing
# # ==============================

# def clean_and_process_audio(file_path, save_dir, filename):

#     try:

#         # 1. Load audio, convert to mono,
#         # and resample to TARGET_SR

#         y, sr = librosa.load(
#             file_path,
#             sr=TARGET_SR,
#             mono=True
#         )

#         # 2. Remove silence

#         y_trimmed, _ = librosa.effects.trim(
#             y,
#             top_db=20
#         )

#         # 3. Discard clips shorter than 1 second

#         if len(y_trimmed) < TARGET_SR:
#             print(f"Skipped short audio: {file_path}")
#             return False

#         # 4. Amplitude Normalization

#         max_val = np.max(np.abs(y_trimmed))

#         if max_val > 0:
#             y_norm = y_trimmed / max_val
#         else:
#             y_norm = y_trimmed

#         # 5. Optional Chunk Segmentation

#         if CHUNK_LENGTH:

#             chunk_samples = int(
#                 CHUNK_LENGTH * TARGET_SR
#             )

#             step_samples = int(
#                 (CHUNK_LENGTH - OVERLAP) * TARGET_SR
#             )

#             if step_samples <= 0:
#                 raise ValueError(
#                     "CHUNK_LENGTH must be greater than OVERLAP"
#                 )

#             num_chunks = 0

#             for i in range(
#                 0,
#                 len(y_norm) - chunk_samples + 1,
#                 step_samples
#             ):

#                 chunk = y_norm[
#                     i:i + chunk_samples
#                 ]

#                 chunk_name = (
#                     f"{Path(filename).stem}"
#                     f"_part{num_chunks}.wav"
#                 )

#                 sf.write(
#                     os.path.join(save_dir, chunk_name),
#                     chunk,
#                     TARGET_SR
#                 )

#                 num_chunks += 1

#         else:

#             # Save complete processed audio

#             sf.write(
#                 os.path.join(save_dir, filename),
#                 y_norm,
#                 TARGET_SR
#             )

#         return True

#     except Exception as e:

#         print(f"Error processing {file_path}: {e}")
#         return False


# # ==============================
# # 4. Main Processing Pipeline
# # ==============================

# def main():

#     input_path = Path(INPUT_DIR)

#     print("Starting audio data cleaning pipeline...")

#     if not input_path.exists():

#         print(f"Error: Directory {INPUT_DIR} not found.")
#         return

#     extensions = {
#         ".mp3",
#         ".wav",
#         ".flac"
#     }

#     # Find all audio files

#     files = [
#         p for p in input_path.rglob("*")
#         if p.is_file()
#         and p.suffix.lower() in extensions
#     ]

#     print(f"Found {len(files)} audio files.")

#     if not files:
#         print("No audio files found.")
#         return

#     processed_count = 0
#     skipped_count = 0

#     # Process each speaker separately

#     for p in tqdm(files, desc="Processing audio"):

#         # Get original speaker name from folder

#         speaker_name = p.parent.name

#         # Create a separate output folder
#         # for each speaker

#         speaker_output_dir = os.path.join(
#             OUTPUT_DIR,
#             speaker_name
#         )

#         ensure_dir(speaker_output_dir)

#         # Process audio file

#         success = clean_and_process_audio(
#             str(p),
#             speaker_output_dir,
#             p.name
#         )

#         if success:
#             processed_count += 1
#         else:
#             skipped_count += 1

#     print("\n" + "=" * 40)

#     print("Audio preprocessing completed!")

#     print(f"Processed files: {processed_count}")

#     print(f"Skipped files: {skipped_count}")

#     print(f"Output directory: {OUTPUT_DIR}")

#     print("=" * 40)


# # ==============================
# # 5. Run Program
# # ==============================

# if __name__ == "__main__":
#     main()
import os
import librosa
import soundfile as sf
import numpy as np
from tqdm import tqdm
from pathlib import Path

# ==============================
# 1. Main Configuration
# ==============================

INPUT_DIR = "./50_speakers_audio_data"
OUTPUT_DIR = "./processed_dataset"

TARGET_SR = 22050

CHUNK_LENGTH = None
OVERLAP = 1.0


# ==============================
# 2. Create Directory
# ==============================

def ensure_dir(directory):
    os.makedirs(directory, exist_ok=True)


# ==============================
# 3. Audio Preprocessing
# ==============================

def clean_and_process_audio(file_path, save_dir, filename):

    try:

        # 1. Load audio, convert to mono,
        # and resample to TARGET_SR

        y, sr = librosa.load(
            file_path,
            sr=TARGET_SR,
            mono=True
        )

        # 2. Remove silence

        y_trimmed, _ = librosa.effects.trim(
            y,
            top_db=20
        )

        # 3. Discard clips shorter than 1 second

        if len(y_trimmed) < TARGET_SR:
            print(f"Skipped short audio: {file_path}")
            return False

        # 4. Amplitude Normalization

        max_val = np.max(np.abs(y_trimmed))

        if max_val > 0:
            y_norm = y_trimmed / max_val
        else:
            y_norm = y_trimmed

        # 5. Optional Chunk Segmentation

        if CHUNK_LENGTH:

            chunk_samples = int(
                CHUNK_LENGTH * TARGET_SR
            )

            step_samples = int(
                (CHUNK_LENGTH - OVERLAP) * TARGET_SR
            )

            if step_samples <= 0:
                raise ValueError(
                    "CHUNK_LENGTH must be greater than OVERLAP"
                )

            num_chunks = 0

            for i in range(
                0,
                len(y_norm) - chunk_samples + 1,
                step_samples
            ):

                chunk = y_norm[
                    i:i + chunk_samples
                ]

                chunk_name = (
                    f"{Path(filename).stem}"
                    f"_part{num_chunks}.wav"
                )

                sf.write(
                    os.path.join(save_dir, chunk_name),
                    chunk,
                    TARGET_SR
                )

                num_chunks += 1

        else:

            # Save complete processed audio

            sf.write(
                os.path.join(save_dir, filename),
                y_norm,
                TARGET_SR
            )

        return True

    except Exception as e:

        print(f"Error processing {file_path}: {e}")
        return False


# ==============================
# 4. Main Processing Pipeline
# ==============================

def main():

    input_path = Path(INPUT_DIR)

    print("Starting audio data cleaning pipeline...")

    if not input_path.exists():

        print(f"Error: Directory {INPUT_DIR} not found.")
        return

    extensions = {
        ".mp3",
        ".wav",
        ".flac"
    }

    # Find all audio files

    files = [
        p for p in input_path.rglob("*")
        if p.is_file()
        and p.suffix.lower() in extensions
    ]

    print(f"Found {len(files)} audio files.")

    if not files:
        print("No audio files found.")
        return

    processed_count = 0
    skipped_count = 0

    # Process each speaker separately

    for p in tqdm(files, desc="Processing audio"):

        # Get original speaker name from folder

        speaker_name = p.parent.name

        # Create a separate output folder
        # for each speaker

        speaker_output_dir = os.path.join(
            OUTPUT_DIR,
            speaker_name
        )

        ensure_dir(speaker_output_dir)

        # Process audio file

        success = clean_and_process_audio(
            str(p),
            speaker_output_dir,
            p.name
        )

        if success:
            processed_count += 1
        else:
            skipped_count += 1

    print("\n" + "=" * 40)

    print("Audio preprocessing completed!")

    print(f"Processed files: {processed_count}")

    print(f"Skipped files: {skipped_count}")

    print(f"Output directory: {OUTPUT_DIR}")

    print("=" * 40)


# ==============================
# 5. Run Program
# ==============================

if __name__ == "__main__":
    main()