# # import re
# # import tempfile
# # from pathlib import Path
# # from collections import Counter

# # import joblib
# # import librosa
# # import numpy as np
# # import pandas as pd
# # import streamlit as st

# # from sklearn.neighbors import KNeighborsClassifier
# # from sklearn.svm import SVC
# # from sklearn.cluster import KMeans
# # from sklearn.metrics import accuracy_score

# # from preprocessing import clean_and_process_audio


# # # =========================================================
# # # 1. Project settings
# # # =========================================================

# # ORIGINAL_DATA_DIR = Path("./50_speakers_audio_data")
# # METADATA_FILE = Path("./test_metadata.csv")

# # SAMPLE_RATE = 22050
# # N_MFCC = 13


# # # =========================================================
# # # 2. Load saved project files
# # # =========================================================

# # @st.cache_resource
# # def load_project_files():
# #     required_files = [
# #         "X_train_scaled.pkl",
# #         "X_test_scaled.pkl",
# #         "y_train.pkl",
# #         "y_test.pkl",
# #         "scaler.pkl",
# #         "imputer.pkl",
# #         "feature_columns.pkl",
# #     ]

# #     missing = [name for name in required_files if not Path(name).exists()]
# #     if missing:
# #         raise FileNotFoundError(
# #             "Missing files: " + ", ".join(missing)
# #         )

# #     return {
# #         "X_train": joblib.load("X_train_scaled.pkl"),
# #         "X_test": joblib.load("X_test_scaled.pkl"),
# #         "y_train": joblib.load("y_train.pkl"),
# #         "y_test": joblib.load("y_test.pkl"),
# #         "scaler": joblib.load("scaler.pkl"),
# #         "imputer": joblib.load("imputer.pkl"),
# #         "feature_columns": joblib.load("feature_columns.pkl"),
# #     }


# # def normalize_speaker(name):
# #     return re.sub(r"^Speaker_?(\d+)$", r"Speaker_\1", str(name))


# # # =========================================================
# # # 3. Extract the same 38 features used in training
# # # =========================================================

# # def extract_features(file_path):
# #     y, sr = librosa.load(file_path, sr=SAMPLE_RATE, mono=True)
# #     features = {}

# #     mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)
# #     for i in range(N_MFCC):
# #         features[f"mfcc_{i+1}_mean"] = np.mean(mfcc[i])
# #         features[f"mfcc_{i+1}_std"] = np.std(mfcc[i])

# #     chroma = librosa.feature.chroma_stft(y=y, sr=sr)
# #     features["chroma_mean"] = np.mean(chroma)
# #     features["chroma_std"] = np.std(chroma)

# #     centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
# #     features["centroid_mean"] = np.mean(centroid)
# #     features["centroid_std"] = np.std(centroid)

# #     bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)
# #     features["bandwidth_mean"] = np.mean(bandwidth)
# #     features["bandwidth_std"] = np.std(bandwidth)

# #     rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
# #     features["rolloff_mean"] = np.mean(rolloff)
# #     features["rolloff_std"] = np.std(rolloff)

# #     zcr = librosa.feature.zero_crossing_rate(y)
# #     features["zcr_mean"] = np.mean(zcr)
# #     features["zcr_std"] = np.std(zcr)

# #     rms = librosa.feature.rms(y=y)
# #     features["rms_mean"] = np.mean(rms)
# #     features["rms_std"] = np.std(rms)

# #     return features


# # # =========================================================
# # # 4. Find original file using filename + speaker label
# # # =========================================================

# # def find_original_audio(filename, speaker):
# #     target_speaker = normalize_speaker(speaker)
# #     matches = []

# #     for file in ORIGINAL_DATA_DIR.rglob(Path(filename).name):
# #         if not file.is_file():
# #             continue

# #         if normalize_speaker(file.parent.name) == target_speaker:
# #             matches.append(file)

# #     if len(matches) == 1:
# #         return matches[0]

# #     if len(matches) == 0:
# #         raise FileNotFoundError(
# #             f"Could not find {filename} inside speaker folder {speaker}."
# #         )

# #     raise ValueError(
# #         f"More than one file named {filename} was found for {speaker}."
# #     )


# # # =========================================================
# # # 5. Train selected algorithms and evaluate test accuracy
# # # =========================================================

# # def train_selected_models(data, selected_algorithms, settings):
# #     X_train = data["X_train"]
# #     X_test = data["X_test"]
# #     y_train = data["y_train"]
# #     y_test = data["y_test"]

# #     models = {}
# #     mappings = {}
# #     scores = {}

# #     if "KNN" in selected_algorithms:
# #         model = KNeighborsClassifier(
# #             n_neighbors=settings["knn_neighbors"],
# #             weights=settings["knn_weights"],
# #             metric=settings["knn_metric"],
# #         )
# #         model.fit(X_train, y_train)
# #         predictions = model.predict(X_test)
# #         models["KNN"] = model
# #         scores["KNN"] = accuracy_score(y_test, predictions)

# #     if "SVM" in selected_algorithms:
# #         model = SVC(
# #             kernel=settings["svm_kernel"],
# #             C=settings["svm_c"],
# #             gamma=settings["svm_gamma"],
# #         )
# #         model.fit(X_train, y_train)
# #         predictions = model.predict(X_test)
# #         models["SVM"] = model
# #         scores["SVM"] = accuracy_score(y_test, predictions)

# #     if "KMeans" in selected_algorithms:
# #         number_of_speakers = len(pd.Series(y_train).unique())

# #         model = KMeans(
# #             n_clusters=number_of_speakers,
# #             random_state=42,
# #             n_init=settings["kmeans_n_init"],
# #             max_iter=settings["kmeans_max_iter"],
# #         )

# #         train_clusters = model.fit_predict(X_train)
# #         train_labels = np.asarray(y_train)
# #         cluster_mapping = {}

# #         for cluster_id in np.unique(train_clusters):
# #             labels_in_cluster = train_labels[train_clusters == cluster_id]
# #             if len(labels_in_cluster):
# #                 cluster_mapping[int(cluster_id)] = Counter(
# #                     labels_in_cluster
# #                 ).most_common(1)[0][0]

# #         test_clusters = model.predict(X_test)
# #         mapped_predictions = [
# #             cluster_mapping.get(int(cluster), "Unknown")
# #             for cluster in test_clusters
# #         ]

# #         models["KMeans"] = model
# #         mappings["KMeans"] = cluster_mapping
# #         scores["KMeans"] = accuracy_score(y_test, mapped_predictions)

# #     return models, mappings, scores


# # # =========================================================
# # # 6. Predict selected audio
# # # =========================================================

# # def predict_audio(audio_path, actual_speaker, data, models, mappings):
# #     with tempfile.TemporaryDirectory() as temp_dir:
# #         success = clean_and_process_audio(
# #             str(audio_path),
# #             temp_dir,
# #             audio_path.name,
# #         )

# #         if not success:
# #             raise RuntimeError("Audio preprocessing failed.")

# #         processed_file = Path(temp_dir) / audio_path.name
# #         features = extract_features(processed_file)

# #         feature_df = pd.DataFrame([features])
# #         feature_df = feature_df.reindex(
# #             columns=data["feature_columns"]
# #         )

# #         X = data["imputer"].transform(feature_df)
# #         X = data["scaler"].transform(X)

# #         results = {}

# #         for algorithm, model in models.items():
# #             if algorithm == "KMeans":
# #                 cluster = int(model.predict(X)[0])
# #                 prediction = mappings["KMeans"].get(cluster, "Unknown")
# #             else:
# #                 prediction = model.predict(X)[0]

# #             results[algorithm] = {
# #                 "prediction": str(prediction),
# #                 "correct": (
# #                     normalize_speaker(prediction)
# #                     == normalize_speaker(actual_speaker)
# #                 ),
# #             }

# #         return results


# # # =========================================================
# # # 7. Streamlit dashboard
# # # =========================================================

# # st.set_page_config(
# #     page_title="Speaker Recognition Dashboard",
# #     page_icon="🎙️",
# #     layout="wide",
# # )

# # st.title("🎙️ Speaker Recognition Dashboard")
# # st.write(
# #     "Choose algorithms and hyperparameters, select an audio file "
# #     "from the test dataset, and view the prediction results."
# # )

# # try:
# #     data = load_project_files()
# # except Exception as error:
# #     st.error(str(error))
# #     st.info(
# #         "Make sure app.py is in the main project folder and "
# #         "model_preparation.py has been run."
# #     )
# #     st.stop()


# # # ----- Read test metadata -----

# # if not METADATA_FILE.exists():
# #     st.error("test_metadata.csv was not found in the project folder.")
# #     st.stop()

# # metadata = pd.read_csv(METADATA_FILE)

# # needed_columns = {"filename", "label"}
# # if not needed_columns.issubset(metadata.columns):
# #     st.error("test_metadata.csv must contain filename and label columns.")
# #     st.stop()

# # metadata = metadata.dropna(subset=["filename", "label"]).reset_index(drop=True)

# # if metadata.empty:
# #     st.error("There are no audio files in test_metadata.csv.")
# #     st.stop()


# # # ----- Algorithm selection -----

# # st.header("1. Choose algorithms")

# # selected_algorithms = st.multiselect(
# #     "Select one or more algorithms",
# #     ["KNN", "SVM", "KMeans"],
# #     default=["KNN", "SVM", "KMeans"],
# # )

# # if not selected_algorithms:
# #     st.warning("Please select at least one algorithm.")
# #     st.stop()


# # # ----- Hyperparameters -----

# # st.header("2. Choose hyperparameters")

# # col1, col2, col3 = st.columns(3)
# # settings = {}

# # with col1:
# #     st.subheader("KNN")
# #     settings["knn_neighbors"] = st.number_input(
# #         "n_neighbors",
# #         min_value=1,
# #         max_value=max(1, len(data["y_train"])),
# #         value=min(5, max(1, len(data["y_train"]))),
# #         step=1,
# #         disabled="KNN" not in selected_algorithms,
# #     )
# #     settings["knn_weights"] = st.selectbox(
# #         "weights",
# #         ["uniform", "distance"],
# #         disabled="KNN" not in selected_algorithms,
# #     )
# #     settings["knn_metric"] = st.selectbox(
# #         "metric",
# #         ["minkowski", "euclidean", "manhattan"],
# #         disabled="KNN" not in selected_algorithms,
# #     )

# # with col2:
# #     st.subheader("SVM")
# #     settings["svm_kernel"] = st.selectbox(
# #         "kernel",
# #         ["rbf", "linear", "poly", "sigmoid"],
# #         disabled="SVM" not in selected_algorithms,
# #     )
# #     settings["svm_c"] = st.select_slider(
# #         "C",
# #         options=[0.1, 1.0, 10.0, 50.0, 100.0],
# #         value=10.0,
# #         disabled="SVM" not in selected_algorithms,
# #     )
# #     settings["svm_gamma"] = st.selectbox(
# #         "gamma",
# #         ["scale", "auto", 0.001, 0.01, 0.1, 1.0],
# #         disabled="SVM" not in selected_algorithms,
# #     )

# # with col3:
# #     st.subheader("KMeans")
# #     st.caption(
# #         "The number of clusters is automatically set to the number "
# #         "of speakers in the training data."
# #     )
# #     settings["kmeans_n_init"] = st.select_slider(
# #         "n_init",
# #         options=[5, 10, 15, 20],
# #         value=10,
# #         disabled="KMeans" not in selected_algorithms,
# #     )
# #     settings["kmeans_max_iter"] = st.select_slider(
# #         "max_iter",
# #         options=[100, 200, 300, 500],
# #         value=300,
# #         disabled="KMeans" not in selected_algorithms,
# #     )


# # # ----- Select an audio file from test dataset -----

# # st.header("3. Select an audio file from Test Dataset")

# # metadata["display_name"] = metadata.apply(
# #     lambda row: f'{row["label"]}  |  {row["filename"]}',
# #     axis=1,
# # )

# # selected_display = st.selectbox(
# #     "Available test audio files",
# #     metadata["display_name"].tolist(),
# # )

# # selected_index = metadata.index[
# #     metadata["display_name"] == selected_display
# # ][0]

# # selected_row = metadata.loc[selected_index]
# # selected_filename = str(selected_row["filename"])
# # actual_speaker = str(selected_row["label"])

# # st.info(f"**Actual Speaker:** {actual_speaker}")
# # st.caption(f"Selected file: {selected_filename}")


# # # ----- Run prediction -----

# # if st.button("Train selected algorithms and predict", type="primary"):
# #     with st.spinner("Training algorithms and predicting speaker..."):
# #         try:
# #             if not ORIGINAL_DATA_DIR.exists():
# #                 raise FileNotFoundError(
# #                     f"Dataset folder not found: {ORIGINAL_DATA_DIR}"
# #                 )

# #             audio_path = find_original_audio(
# #                 selected_filename,
# #                 actual_speaker,
# #             )

# #             models, mappings, scores = train_selected_models(
# #                 data,
# #                 selected_algorithms,
# #                 settings,
# #             )

# #             results = predict_audio(
# #                 audio_path,
# #                 actual_speaker,
# #                 data,
# #                 models,
# #                 mappings,
# #             )

# #             st.success("Prediction completed successfully!")

# #             st.header("4. Model accuracy on Test Set")
# #             accuracy_columns = st.columns(len(scores))

# #             for column, (algorithm, score) in zip(
# #                 accuracy_columns,
# #                 scores.items(),
# #             ):
# #                 column.metric(
# #                     f"{algorithm} Accuracy",
# #                     f"{score * 100:.2f}%",
# #                 )

# #             st.header("5. Speaker Recognition Results")
# #             st.write(f"**Actual Speaker:** `{actual_speaker}`")

# #             for algorithm, result in results.items():
# #                 st.write(
# #                     f"**{algorithm} Prediction:** "
# #                     f"`{result['prediction']}`"
# #                 )

# #                 if result["correct"]:
# #                     st.success(f"{algorithm} Correct: True")
# #                 else:
# #                     st.error(f"{algorithm} Correct: False")

# #             st.divider()
# #             st.subheader("Final Comparison")

# #             result_table = []
# #             for algorithm, result in results.items():
# #                 result_table.append({
# #                     "Algorithm": algorithm,
# #                     "Prediction": result["prediction"],
# #                     "Correct": result["correct"],
# #                     "Test Accuracy": f"{scores[algorithm] * 100:.2f}%",
# #                 })

# #             st.dataframe(
# #                 pd.DataFrame(result_table),
# #                 use_container_width=True,
# #                 hide_index=True,
# #             )

# #         except Exception as error:
# #             st.error(f"Error: {error}")
# import re
# import tempfile
# from pathlib import Path
# from collections import Counter

# import joblib
# import librosa
# import librosa.display
# import numpy as np
# import pandas as pd
# import streamlit as st
# import matplotlib.pyplot as plt

# from sklearn.neighbors import KNeighborsClassifier
# from sklearn.svm import SVC
# from sklearn.cluster import KMeans
# from sklearn.metrics import accuracy_score, confusion_matrix, silhouette_score
# from sklearn.decomposition import PCA

# from preprocessing import clean_and_process_audio


# # =========================================================
# # 1. Project settings
# # =========================================================

# ORIGINAL_DATA_DIR = Path("./50_speakers_audio_data")
# METADATA_FILE = Path("./test_metadata.csv")

# SAMPLE_RATE = 22050
# N_MFCC = 13


# # =========================================================
# # 2. Load existing prepared data (no feature extraction again)
# # =========================================================

# @st.cache_resource
# def load_project_files():
#     required_files = [
#         "X_train_scaled.pkl",
#         "X_test_scaled.pkl",
#         "y_train.pkl",
#         "y_test.pkl",
#         "scaler.pkl",
#         "imputer.pkl",
#         "feature_columns.pkl",
#     ]

#     missing = [name for name in required_files if not Path(name).exists()]
#     if missing:
#         raise FileNotFoundError("Missing files: " + ", ".join(missing))

#     return {
#         "X_train": joblib.load("X_train_scaled.pkl"),
#         "X_test": joblib.load("X_test_scaled.pkl"),
#         "y_train": joblib.load("y_train.pkl"),
#         "y_test": joblib.load("y_test.pkl"),
#         "scaler": joblib.load("scaler.pkl"),
#         "imputer": joblib.load("imputer.pkl"),
#         "feature_columns": joblib.load("feature_columns.pkl"),
#     }


# def normalize_speaker(name):
#     return re.sub(r"^Speaker_?(\d+)$", r"Speaker_\1", str(name))


# # =========================================================
# # 3. Extract the same 38 features used during original training
# # =========================================================

# def extract_features(file_path):
#     y, sr = librosa.load(file_path, sr=SAMPLE_RATE, mono=True)
#     features = {}

#     mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)
#     for i in range(N_MFCC):
#         features[f"mfcc_{i+1}_mean"] = np.mean(mfcc[i])
#         features[f"mfcc_{i+1}_std"] = np.std(mfcc[i])

#     chroma = librosa.feature.chroma_stft(y=y, sr=sr)
#     features["chroma_mean"] = np.mean(chroma)
#     features["chroma_std"] = np.std(chroma)

#     centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
#     features["centroid_mean"] = np.mean(centroid)
#     features["centroid_std"] = np.std(centroid)

#     bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)
#     features["bandwidth_mean"] = np.mean(bandwidth)
#     features["bandwidth_std"] = np.std(bandwidth)

#     rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
#     features["rolloff_mean"] = np.mean(rolloff)
#     features["rolloff_std"] = np.std(rolloff)

#     zcr = librosa.feature.zero_crossing_rate(y)
#     features["zcr_mean"] = np.mean(zcr)
#     features["zcr_std"] = np.std(zcr)

#     rms = librosa.feature.rms(y=y)
#     features["rms_mean"] = np.mean(rms)
#     features["rms_std"] = np.std(rms)

#     return features


# # =========================================================
# # 4. Find selected file from Test Dataset metadata
# # =========================================================

# def find_original_audio(filename, speaker):
#     target_speaker = normalize_speaker(speaker)
#     matches = []

#     for file in ORIGINAL_DATA_DIR.rglob(Path(filename).name):
#         if file.is_file() and normalize_speaker(file.parent.name) == target_speaker:
#             matches.append(file)

#     if len(matches) == 1:
#         return matches[0]
#     if len(matches) == 0:
#         raise FileNotFoundError(
#             f"Could not find {filename} inside speaker folder {speaker}."
#         )
#     raise ValueError(
#         f"More than one file named {filename} was found for {speaker}."
#     )


# # =========================================================
# # 5. Train selected algorithms and evaluate them
# # =========================================================

# def train_selected_models(data, selected_algorithms, settings):
#     X_train = data["X_train"]
#     X_test = data["X_test"]
#     y_train = data["y_train"]
#     y_test = data["y_test"]

#     models = {}
#     mappings = {}
#     scores = {}
#     test_predictions = {}

#     if "KNN" in selected_algorithms:
#         model = KNeighborsClassifier(
#             n_neighbors=settings["knn_neighbors"],
#             weights=settings["knn_weights"],
#             metric=settings["knn_metric"],
#         )
#         model.fit(X_train, y_train)
#         predictions = model.predict(X_test)
#         models["KNN"] = model
#         test_predictions["KNN"] = predictions
#         scores["KNN"] = accuracy_score(y_test, predictions)

#     if "SVM" in selected_algorithms:
#         model = SVC(
#             kernel=settings["svm_kernel"],
#             C=settings["svm_c"],
#             gamma=settings["svm_gamma"],
#         )
#         model.fit(X_train, y_train)
#         predictions = model.predict(X_test)
#         models["SVM"] = model
#         test_predictions["SVM"] = predictions
#         scores["SVM"] = accuracy_score(y_test, predictions)

#     if "KMeans" in selected_algorithms:
#         number_of_speakers = len(pd.Series(y_train).unique())
#         model = KMeans(
#             n_clusters=number_of_speakers,
#             random_state=42,
#             n_init=settings["kmeans_n_init"],
#             max_iter=settings["kmeans_max_iter"],
#         )

#         train_clusters = model.fit_predict(X_train)
#         train_labels = np.asarray(y_train)
#         cluster_mapping = {}

#         for cluster_id in np.unique(train_clusters):
#             labels_in_cluster = train_labels[train_clusters == cluster_id]
#             if len(labels_in_cluster):
#                 cluster_mapping[int(cluster_id)] = Counter(
#                     labels_in_cluster
#                 ).most_common(1)[0][0]

#         test_clusters = model.predict(X_test)
#         predictions = np.array([
#             cluster_mapping.get(int(cluster), "Unknown")
#             for cluster in test_clusters
#         ])

#         models["KMeans"] = model
#         mappings["KMeans"] = cluster_mapping
#         test_predictions["KMeans"] = predictions
#         scores["KMeans"] = accuracy_score(y_test, predictions)

#     return models, mappings, scores, test_predictions


# # =========================================================
# # 6. Predict selected audio file
# # =========================================================

# def predict_audio(audio_path, actual_speaker, data, models, mappings):
#     with tempfile.TemporaryDirectory() as temp_dir:
#         success = clean_and_process_audio(
#             str(audio_path), temp_dir, audio_path.name
#         )
#         if not success:
#             raise RuntimeError("Audio preprocessing failed.")

#         processed_file = Path(temp_dir) / audio_path.name
#         features = extract_features(processed_file)

#         feature_df = pd.DataFrame([features])
#         feature_df = feature_df.reindex(columns=data["feature_columns"])

#         X = data["imputer"].transform(feature_df)
#         X = data["scaler"].transform(X)

#         results = {}
#         for algorithm, model in models.items():
#             if algorithm == "KMeans":
#                 cluster = int(model.predict(X)[0])
#                 prediction = mappings["KMeans"].get(cluster, "Unknown")
#             else:
#                 prediction = model.predict(X)[0]

#             results[algorithm] = {
#                 "prediction": str(prediction),
#                 "correct": (
#                     normalize_speaker(prediction)
#                     == normalize_speaker(actual_speaker)
#                 ),
#             }

#         return results


# # =========================================================
# # 7. Visualization functions
# # =========================================================

# def show_accuracy_chart(scores):
#     fig, ax = plt.subplots(figsize=(8, 4))
#     names = list(scores.keys())
#     values = [scores[name] * 100 for name in names]

#     bars = ax.bar(names, values)
#     ax.set_title("Algorithm Accuracy Comparison")
#     ax.set_ylabel("Accuracy (%)")
#     ax.set_ylim(0, 100)
#     ax.grid(axis="y", alpha=0.25)

#     for bar, value in zip(bars, values):
#         ax.text(
#             bar.get_x() + bar.get_width() / 2,
#             bar.get_height() + 1,
#             f"{value:.2f}%",
#             ha="center",
#             va="bottom",
#         )

#     fig.tight_layout()
#     st.pyplot(fig)
#     plt.close(fig)


# def show_confusion_matrices(data, test_predictions):
#     labels = sorted(pd.Series(data["y_test"]).astype(str).unique())

#     for algorithm, predictions in test_predictions.items():
#         cm = confusion_matrix(
#             data["y_test"],
#             predictions,
#             labels=labels,
#         )

#         fig, ax = plt.subplots(figsize=(11, 9))
#         image = ax.imshow(cm, interpolation="nearest", aspect="auto")
#         ax.set_title(f"{algorithm} - Confusion Matrix")
#         ax.set_xlabel("Predicted Speaker")
#         ax.set_ylabel("Actual Speaker")
#         ax.set_xticks(range(len(labels)))
#         ax.set_yticks(range(len(labels)))
#         ax.set_xticklabels(labels, rotation=90, fontsize=6)
#         ax.set_yticklabels(labels, fontsize=6)
#         fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
#         fig.tight_layout()
#         st.pyplot(fig)
#         plt.close(fig)


# def show_kmeans_pca(data, kmeans_model):
#     X_train = np.asarray(data["X_train"])
#     labels = kmeans_model.labels_

#     # Use a reproducible sample if the dataset is large.
#     if len(X_train) > 2000:
#         rng = np.random.RandomState(42)
#         indices = rng.choice(len(X_train), 2000, replace=False)
#         X_sample = X_train[indices]
#         cluster_sample = labels[indices]
#     else:
#         X_sample = X_train
#         cluster_sample = labels

#     pca = PCA(n_components=2, random_state=42)
#     points = pca.fit_transform(X_sample)

#     fig, ax = plt.subplots(figsize=(9, 6))
#     scatter = ax.scatter(
#         points[:, 0],
#         points[:, 1],
#         c=cluster_sample,
#         cmap="tab20",
#         s=22,
#         alpha=0.75,
#     )
#     ax.set_title("KMeans Clusters - PCA 2D")
#     ax.set_xlabel("Principal Component 1")
#     ax.set_ylabel("Principal Component 2")
#     fig.colorbar(scatter, ax=ax, label="Cluster")
#     fig.tight_layout()
#     st.pyplot(fig)
#     plt.close(fig)

#     if len(np.unique(cluster_sample)) > 1 and len(X_sample) > len(np.unique(cluster_sample)):
#         score = silhouette_score(
#             X_sample,
#             cluster_sample,
#             sample_size=min(1000, len(X_sample)),
#             random_state=42,
#         )
#         st.metric("KMeans Silhouette Score (sample)", f"{score:.4f}")


# def show_audio_visualizations(audio_path):
#     y, sr = librosa.load(audio_path, sr=SAMPLE_RATE, mono=True)

#     st.subheader("Audio Waveform")
#     fig, ax = plt.subplots(figsize=(10, 3))
#     librosa.display.waveshow(y, sr=sr, ax=ax)
#     ax.set_title("Audio Waveform")
#     ax.set_xlabel("Time (seconds)")
#     ax.set_ylabel("Amplitude")
#     fig.tight_layout()
#     st.pyplot(fig)
#     plt.close(fig)

#     st.subheader("MFCC Visualization")
#     mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)
#     fig, ax = plt.subplots(figsize=(10, 4))
#     image = librosa.display.specshow(
#         mfcc,
#         x_axis="time",
#         sr=sr,
#         ax=ax,
#     )
#     ax.set_title("MFCC (13 Coefficients)")
#     fig.colorbar(image, ax=ax, format="%+2.0f")
#     fig.tight_layout()
#     st.pyplot(fig)
#     plt.close(fig)

#     st.subheader("Spectrogram")
#     stft = np.abs(librosa.stft(y))
#     db = librosa.amplitude_to_db(stft, ref=np.max)
#     fig, ax = plt.subplots(figsize=(10, 4))
#     image = librosa.display.specshow(
#         db,
#         sr=sr,
#         x_axis="time",
#         y_axis="hz",
#         ax=ax,
#     )
#     ax.set_title("Audio Spectrogram")
#     fig.colorbar(image, ax=ax, format="%+2.0f dB")
#     fig.tight_layout()
#     st.pyplot(fig)
#     plt.close(fig)


# # =========================================================
# # 8. Streamlit dashboard
# # =========================================================

# st.set_page_config(
#     page_title="Speaker Recognition Dashboard",
#     page_icon="🎙️",
#     layout="wide",
# )

# st.title("🎙️ Speaker Recognition Dashboard")
# st.write(
#     "Select algorithms, tune hyperparameters, choose a file from "
#     "the Test Dataset, and view prediction results and visualizations."
# )

# try:
#     data = load_project_files()
# except Exception as error:
#     st.error(str(error))
#     st.info(
#         "Keep app.py in the main project folder and make sure "
#         "model_preparation.py has already been run."
#     )
#     st.stop()


# # Load the existing test metadata. No new split is created.
# if not METADATA_FILE.exists():
#     st.error("test_metadata.csv was not found in the project folder.")
#     st.stop()

# metadata = pd.read_csv(METADATA_FILE)
# if not {"filename", "label"}.issubset(metadata.columns):
#     st.error("test_metadata.csv must contain filename and label columns.")
#     st.stop()

# metadata = metadata.dropna(subset=["filename", "label"]).reset_index(drop=True)
# if metadata.empty:
#     st.error("No test audio files were found in test_metadata.csv.")
#     st.stop()


# st.header("1. Choose algorithms")
# selected_algorithms = st.multiselect(
#     "Select one or more algorithms",
#     ["KNN", "SVM", "KMeans"],
#     default=["KNN", "SVM", "KMeans"],
# )
# if not selected_algorithms:
#     st.warning("Please select at least one algorithm.")
#     st.stop()


# st.header("2. Hyperparameters")
# col1, col2, col3 = st.columns(3)
# settings = {}

# with col1:
#     st.subheader("KNN")
#     settings["knn_neighbors"] = st.number_input(
#         "n_neighbors",
#         min_value=1,
#         max_value=max(1, len(data["y_train"])),
#         value=min(5, max(1, len(data["y_train"]))),
#         step=1,
#         disabled="KNN" not in selected_algorithms,
#     )
#     settings["knn_weights"] = st.selectbox(
#         "weights", ["uniform", "distance"],
#         disabled="KNN" not in selected_algorithms,
#     )
#     settings["knn_metric"] = st.selectbox(
#         "metric", ["minkowski", "euclidean", "manhattan"],
#         disabled="KNN" not in selected_algorithms,
#     )

# with col2:
#     st.subheader("SVM")
#     settings["svm_kernel"] = st.selectbox(
#         "kernel", ["rbf", "linear", "poly", "sigmoid"],
#         disabled="SVM" not in selected_algorithms,
#     )
#     settings["svm_c"] = st.select_slider(
#         "C", options=[0.1, 1.0, 10.0, 50.0, 100.0], value=10.0,
#         disabled="SVM" not in selected_algorithms,
#     )
#     settings["svm_gamma"] = st.selectbox(
#         "gamma", ["scale", "auto", 0.001, 0.01, 0.1, 1.0],
#         disabled="SVM" not in selected_algorithms,
#     )

# with col3:
#     st.subheader("KMeans")
#     st.caption(
#         "n_clusters is set automatically to the number of speakers in Train."
#     )
#     settings["kmeans_n_init"] = st.select_slider(
#         "n_init", options=[5, 10, 15, 20], value=10,
#         disabled="KMeans" not in selected_algorithms,
#     )
#     settings["kmeans_max_iter"] = st.select_slider(
#         "max_iter", options=[100, 200, 300, 500], value=300,
#         disabled="KMeans" not in selected_algorithms,
#     )


# st.header("3. Select an audio file from Test Dataset")
# metadata["display_name"] = metadata.apply(
#     lambda row: f'{row["label"]} | {row["filename"]}',
#     axis=1,
# )
# selected_display = st.selectbox(
#     "Available test audio files",
#     metadata["display_name"].tolist(),
# )
# selected_row = metadata.loc[
#     metadata["display_name"] == selected_display
# ].iloc[0]

# selected_filename = str(selected_row["filename"])
# actual_speaker = str(selected_row["label"])

# st.info(f"Actual Speaker: **{actual_speaker}**")
# st.caption(f"Selected file: {selected_filename}")


# if st.button("Train selected algorithms and predict", type="primary"):
#     with st.spinner("Training selected algorithms and analyzing audio..."):
#         try:
#             if not ORIGINAL_DATA_DIR.exists():
#                 raise FileNotFoundError(
#                     f"Dataset folder not found: {ORIGINAL_DATA_DIR}"
#                 )

#             audio_path = find_original_audio(
#                 selected_filename,
#                 actual_speaker,
#             )

#             models, mappings, scores, test_predictions = train_selected_models(
#                 data,
#                 selected_algorithms,
#                 settings,
#             )

#             results = predict_audio(
#                 audio_path,
#                 actual_speaker,
#                 data,
#                 models,
#                 mappings,
#             )

#             st.success("Prediction completed successfully!")
#             st.write(f"**Selected file:** `{audio_path}`")

#             st.header("4. Speaker Recognition Results")
#             st.write(f"**Actual Speaker:** `{actual_speaker}`")

#             result_rows = []
#             for algorithm, result in results.items():
#                 st.write(
#                     f"**{algorithm} Prediction:** `{result['prediction']}`"
#                 )
#                 if result["correct"]:
#                     st.success(f"{algorithm} Correct: True")
#                 else:
#                     st.error(f"{algorithm} Correct: False")

#                 result_rows.append({
#                     "Algorithm": algorithm,
#                     "Prediction": result["prediction"],
#                     "Correct": result["correct"],
#                     "Test Accuracy": f"{scores[algorithm] * 100:.2f}%",
#                 })

#             st.dataframe(
#                 pd.DataFrame(result_rows),
#                 use_container_width=True,
#                 hide_index=True,
#             )

#             st.header("5. Visualization")

#             tab1, tab2, tab3, tab4 = st.tabs([
#                 "Accuracy Comparison",
#                 "Confusion Matrix",
#                 "KMeans Clustering",
#                 "Audio Analysis",
#             ])

#             with tab1:
#                 st.subheader("Algorithm Accuracy Comparison")
#                 show_accuracy_chart(scores)
#                 st.caption(
#                     "Accuracy is calculated on the existing Test Set "
#                     "using the selected hyperparameters."
#                 )

#             with tab2:
#                 st.subheader("Confusion Matrices")
#                 st.caption(
#                     "Rows represent actual speakers; columns represent "
#                     "predicted speakers. Diagonal cells are correct predictions."
#                 )
#                 show_confusion_matrices(data, test_predictions)

#             with tab3:
#                 if "KMeans" in models:
#                     st.subheader("KMeans Clusters using PCA")
#                     show_kmeans_pca(data, models["KMeans"])
#                 else:
#                     st.info("Select KMeans to display the clustering visualization.")

#             with tab4:
#                 show_audio_visualizations(audio_path)

#         except Exception as error:
#             st.error(f"Error: {error}")
import re
import tempfile
from pathlib import Path
from collections import Counter

import joblib
import librosa
import librosa.display
import soundfile as sf
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.svm import SVC
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, confusion_matrix, silhouette_score
from sklearn.decomposition import PCA


# =========================================================
# 1. Project settings
# =========================================================

ORIGINAL_DATA_DIR = Path("./50_speakers_audio_data")
METADATA_FILE = Path("./test_metadata.csv")

SAMPLE_RATE = 22050
N_MFCC = 13


# =========================================================
# 2. Load existing prepared data
# =========================================================

@st.cache_resource
def load_project_files():

    required_files = [
        "X_train_scaled.pkl",
        "X_test_scaled.pkl",
        "y_train.pkl",
        "y_test.pkl",
        "scaler.pkl",
        "imputer.pkl",
        "feature_columns.pkl",
    ]

    missing = [
        name for name in required_files
        if not Path(name).exists()
    ]

    if missing:
        raise FileNotFoundError(
            "Missing files: " + ", ".join(missing)
        )

    return {
        "X_train": joblib.load("X_train_scaled.pkl"),
        "X_test": joblib.load("X_test_scaled.pkl"),
        "y_train": joblib.load("y_train.pkl"),
        "y_test": joblib.load("y_test.pkl"),
        "scaler": joblib.load("scaler.pkl"),
        "imputer": joblib.load("imputer.pkl"),
        "feature_columns": joblib.load("feature_columns.pkl"),
    }


def normalize_speaker(name):
    return re.sub(
        r"^Speaker_?(\d+)$",
        r"Speaker_\1",
        str(name)
    )


# =========================================================
# 3. Audio preprocessing
# Same steps as preprocessing.py
# No import from preprocessing.py
# =========================================================

def preprocess_for_prediction(audio_path, temp_dir):

    audio_path = Path(audio_path)

    output_dir = Path(temp_dir) / "processed"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_filename = (
        audio_path.stem + "_processed.wav"
    )

    output_path = output_dir / output_filename

    try:

        # 1. Load audio, convert to mono,
        # and resample to 22050 Hz

        y, sr = librosa.load(
            str(audio_path),
            sr=SAMPLE_RATE,
            mono=True
        )

        # 2. Remove silence

        y_trimmed, _ = librosa.effects.trim(
            y,
            top_db=20
        )

        # 3. Discard clips shorter than 1 second

        if len(y_trimmed) < SAMPLE_RATE:
            raise ValueError(
                "Audio is shorter than 1 second."
            )

        # 4. Amplitude normalization

        max_val = np.max(np.abs(y_trimmed))

        if max_val > 0:
            y_norm = y_trimmed / max_val
        else:
            y_norm = y_trimmed

        # 5. Save processed audio as WAV

        sf.write(
            str(output_path),
            y_norm,
            SAMPLE_RATE
        )

        return str(output_path)

    except Exception as e:

        raise ValueError(
            f"Audio preprocessing failed: {e}"
        )


# =========================================================
# 4. Extract the same 38 features
# =========================================================

def extract_features(file_path):

    y, sr = librosa.load(
        file_path,
        sr=SAMPLE_RATE,
        mono=True
    )

    features = {}

    mfcc = librosa.feature.mfcc(
        y=y,
        sr=sr,
        n_mfcc=N_MFCC
    )

    for i in range(N_MFCC):

        features[f"mfcc_{i+1}_mean"] = np.mean(mfcc[i])
        features[f"mfcc_{i+1}_std"] = np.std(mfcc[i])

    chroma = librosa.feature.chroma_stft(
        y=y,
        sr=sr
    )

    features["chroma_mean"] = np.mean(chroma)
    features["chroma_std"] = np.std(chroma)

    centroid = librosa.feature.spectral_centroid(
        y=y,
        sr=sr
    )

    features["centroid_mean"] = np.mean(centroid)
    features["centroid_std"] = np.std(centroid)

    bandwidth = librosa.feature.spectral_bandwidth(
        y=y,
        sr=sr
    )

    features["bandwidth_mean"] = np.mean(bandwidth)
    features["bandwidth_std"] = np.std(bandwidth)

    rolloff = librosa.feature.spectral_rolloff(
        y=y,
        sr=sr
    )

    features["rolloff_mean"] = np.mean(rolloff)
    features["rolloff_std"] = np.std(rolloff)

    zcr = librosa.feature.zero_crossing_rate(y)

    features["zcr_mean"] = np.mean(zcr)
    features["zcr_std"] = np.std(zcr)

    rms = librosa.feature.rms(y=y)

    features["rms_mean"] = np.mean(rms)
    features["rms_std"] = np.std(rms)

    return features


# =========================================================
# 5. Prepare features for prediction
# =========================================================

def prepare_audio_features(processed_path, data):

    features = extract_features(processed_path)

    feature_df = pd.DataFrame([features])

    feature_df = feature_df.reindex(
        columns=data["feature_columns"]
    )

    X = data["imputer"].transform(feature_df)

    X = data["scaler"].transform(X)

    return X


# =========================================================
# 6. Find selected file from Test Dataset
# =========================================================

def find_original_audio(filename, speaker):

    target_speaker = normalize_speaker(speaker)

    matches = []

    for file in ORIGINAL_DATA_DIR.rglob(
        Path(filename).name
    ):

        if (
            file.is_file()
            and normalize_speaker(file.parent.name)
            == target_speaker
        ):

            matches.append(file)

    if len(matches) == 1:
        return matches[0]

    if len(matches) == 0:

        raise FileNotFoundError(
            f"Could not find {filename} "
            f"inside speaker folder {speaker}."
        )

    raise ValueError(
        f"More than one file named {filename} "
        f"was found for {speaker}."
    )


# =========================================================
# 7. Train selected algorithms and evaluate
# =========================================================

def train_selected_models(data, selected_algorithms, settings):

    X_train = data["X_train"]
    X_test = data["X_test"]

    y_train = data["y_train"]
    y_test = data["y_test"]

    models = {}
    mappings = {}
    scores = {}
    test_predictions = {}

    if "KNN" in selected_algorithms:

        model = KNeighborsClassifier(
            n_neighbors=settings["knn_neighbors"],
            weights=settings["knn_weights"],
            metric=settings["knn_metric"],
        )

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        models["KNN"] = model

        test_predictions["KNN"] = predictions

        scores["KNN"] = accuracy_score(
            y_test,
            predictions
        )

    if "SVM" in selected_algorithms:

        model = SVC(
            kernel=settings["svm_kernel"],
            C=settings["svm_c"],
            gamma=settings["svm_gamma"],
        )

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        models["SVM"] = model

        test_predictions["SVM"] = predictions

        scores["SVM"] = accuracy_score(
            y_test,
            predictions
        )

    if "KMeans" in selected_algorithms:

        number_of_speakers = len(
            pd.Series(y_train).unique()
        )

        model = KMeans(
            n_clusters=number_of_speakers,
            random_state=42,
            n_init=settings["kmeans_n_init"],
            max_iter=settings["kmeans_max_iter"],
        )

        train_clusters = model.fit_predict(X_train)

        train_labels = np.asarray(y_train)

        cluster_mapping = {}

        for cluster_id in np.unique(train_clusters):

            labels_in_cluster = train_labels[
                train_clusters == cluster_id
            ]

            if len(labels_in_cluster):

                cluster_mapping[int(cluster_id)] = Counter(
                    labels_in_cluster
                ).most_common(1)[0][0]

        test_clusters = model.predict(X_test)

        predictions = np.array([
            cluster_mapping.get(int(cluster), "Unknown")
            for cluster in test_clusters
        ])

        models["KMeans"] = model

        mappings["KMeans"] = cluster_mapping

        test_predictions["KMeans"] = predictions

        scores["KMeans"] = accuracy_score(
            y_test,
            predictions
        )

    return models, mappings, scores, test_predictions


# =========================================================
# 8. Predict selected Test Dataset audio
# =========================================================

def predict_audio(
    audio_path,
    actual_speaker,
    data,
    models,
    mappings
):

    with tempfile.TemporaryDirectory() as temp_dir:

        processed_file = preprocess_for_prediction(
            audio_path,
            temp_dir
        )

        X = prepare_audio_features(
            processed_file,
            data
        )

        results = {}

        for algorithm, model in models.items():

            if algorithm == "KMeans":

                cluster = int(model.predict(X)[0])

                prediction = mappings["KMeans"].get(
                    cluster,
                    "Unknown"
                )

            else:

                prediction = model.predict(X)[0]

            results[algorithm] = {

                "prediction": str(prediction),

                "correct": (
                    normalize_speaker(prediction)
                    == normalize_speaker(actual_speaker)
                ),
            }

        return results


# =========================================================
# 9. Unknown Speaker Detection
# =========================================================

def get_unknown_threshold(data, algorithm, model):

    X_train = np.asarray(data["X_train"])

    if algorithm in ["KNN", "SVM"]:

        neighbors = NearestNeighbors(
            n_neighbors=2,
            metric="euclidean"
        )

        neighbors.fit(X_train)

        distances, _ = neighbors.kneighbors(X_train)

        train_distances = distances[:, 1]

        threshold = np.percentile(
            train_distances,
            99
        )

        return max(float(threshold), 1e-8)

    if algorithm == "KMeans":

        distances = model.transform(X_train)

        assigned_distances = np.min(
            distances,
            axis=1
        )

        threshold = np.percentile(
            assigned_distances,
            99
        )

        return max(float(threshold), 1e-8)

    return None


def predict_unknown_audio(
    uploaded_file,
    data,
    models,
    mappings
):

    with tempfile.TemporaryDirectory() as temp_dir:

        original_path = (
            Path(temp_dir) / uploaded_file.name
        )

        with open(original_path, "wb") as f:

            f.write(uploaded_file.getbuffer())

        processed_path = preprocess_for_prediction(
            original_path,
            temp_dir
        )

        X = prepare_audio_features(
            processed_path,
            data
        )

        results = {}

        X_train = np.asarray(data["X_train"])

        for algorithm, model in models.items():

            if algorithm == "KMeans":

                cluster = int(model.predict(X)[0])

                prediction = mappings["KMeans"].get(
                    cluster,
                    "Unknown"
                )

                distances = model.transform(X)

                distance = float(
                    distances[0, cluster]
                )

            else:

                prediction = model.predict(X)[0]

                nearest = NearestNeighbors(
                    n_neighbors=1,
                    metric="euclidean"
                )

                nearest.fit(X_train)

                distances, _ = nearest.kneighbors(X)

                distance = float(distances[0][0])

            threshold = get_unknown_threshold(
                data,
                algorithm,
                model
            )

            is_unknown = distance > threshold

            results[algorithm] = {

                "prediction": (
                    "Unknown Speaker"
                    if is_unknown
                    else str(prediction)
                ),

                "predicted_speaker": str(prediction),

                "distance": distance,

                "threshold": threshold,

                "is_unknown": is_unknown,
            }

        return results


# =========================================================
# 10. Visualization functions
# =========================================================

def show_accuracy_chart(scores):

    fig, ax = plt.subplots(figsize=(8, 4))

    names = list(scores.keys())

    values = [
        scores[name] * 100
        for name in names
    ]

    bars = ax.bar(names, values)

    ax.set_title("Algorithm Accuracy Comparison")

    ax.set_ylabel("Accuracy (%)")

    ax.set_ylim(0, 100)

    ax.grid(axis="y", alpha=0.25)

    for bar, value in zip(bars, values):

        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1,
            f"{value:.2f}%",
            ha="center",
            va="bottom",
        )

    fig.tight_layout()

    st.pyplot(fig)

    plt.close(fig)


def show_confusion_matrices(data, test_predictions):

    labels = sorted(
        pd.Series(data["y_test"]).astype(str).unique()
    )

    for algorithm, predictions in test_predictions.items():

        cm = confusion_matrix(
            data["y_test"],
            predictions,
            labels=labels,
        )

        fig, ax = plt.subplots(figsize=(11, 9))

        image = ax.imshow(
            cm,
            interpolation="nearest",
            aspect="auto"
        )

        ax.set_title(
            f"{algorithm} - Confusion Matrix"
        )

        ax.set_xlabel("Predicted Speaker")

        ax.set_ylabel("Actual Speaker")

        ax.set_xticks(range(len(labels)))

        ax.set_yticks(range(len(labels)))

        ax.set_xticklabels(
            labels,
            rotation=90,
            fontsize=6
        )

        ax.set_yticklabels(
            labels,
            fontsize=6
        )

        fig.colorbar(
            image,
            ax=ax,
            fraction=0.046,
            pad=0.04
        )

        fig.tight_layout()

        st.pyplot(fig)

        plt.close(fig)


def show_kmeans_pca(data, kmeans_model):

    X_train = np.asarray(data["X_train"])

    labels = kmeans_model.labels_

    if len(X_train) > 2000:

        rng = np.random.RandomState(42)

        indices = rng.choice(
            len(X_train),
            2000,
            replace=False
        )

        X_sample = X_train[indices]

        cluster_sample = labels[indices]

    else:

        X_sample = X_train

        cluster_sample = labels

    pca = PCA(
        n_components=2,
        random_state=42
    )

    points = pca.fit_transform(X_sample)

    fig, ax = plt.subplots(figsize=(9, 6))

    scatter = ax.scatter(
        points[:, 0],
        points[:, 1],
        c=cluster_sample,
        cmap="tab20",
        s=22,
        alpha=0.75,
    )

    ax.set_title("KMeans Clusters - PCA 2D")

    ax.set_xlabel("Principal Component 1")

    ax.set_ylabel("Principal Component 2")

    fig.colorbar(
        scatter,
        ax=ax,
        label="Cluster"
    )

    fig.tight_layout()

    st.pyplot(fig)

    plt.close(fig)

    if (
        len(np.unique(cluster_sample)) > 1
        and len(X_sample) > len(np.unique(cluster_sample))
    ):

        score = silhouette_score(
            X_sample,
            cluster_sample,
            sample_size=min(1000, len(X_sample)),
            random_state=42,
        )

        st.metric(
            "KMeans Silhouette Score (sample)",
            f"{score:.4f}"
        )


def show_audio_visualizations(audio_path):

    y, sr = librosa.load(
        audio_path,
        sr=SAMPLE_RATE,
        mono=True
    )

    st.subheader("Audio Waveform")

    fig, ax = plt.subplots(figsize=(10, 3))

    librosa.display.waveshow(
        y,
        sr=sr,
        ax=ax
    )

    ax.set_title("Audio Waveform")

    ax.set_xlabel("Time (seconds)")

    ax.set_ylabel("Amplitude")

    fig.tight_layout()

    st.pyplot(fig)

    plt.close(fig)

    st.subheader("MFCC Visualization")

    mfcc = librosa.feature.mfcc(
        y=y,
        sr=sr,
        n_mfcc=N_MFCC
    )

    fig, ax = plt.subplots(figsize=(10, 4))

    image = librosa.display.specshow(
        mfcc,
        x_axis="time",
        sr=sr,
        ax=ax,
    )

    ax.set_title("MFCC (13 Coefficients)")

    fig.colorbar(
        image,
        ax=ax,
        format="%+2.0f"
    )

    fig.tight_layout()

    st.pyplot(fig)

    plt.close(fig)

    st.subheader("Spectrogram")

    stft = np.abs(librosa.stft(y))

    db = librosa.amplitude_to_db(
        stft,
        ref=np.max
    )

    fig, ax = plt.subplots(figsize=(10, 4))

    image = librosa.display.specshow(
        db,
        sr=sr,
        x_axis="time",
        y_axis="hz",
        ax=ax,
    )

    ax.set_title("Audio Spectrogram")

    fig.colorbar(
        image,
        ax=ax,
        format="%+2.0f dB"
    )

    fig.tight_layout()

    st.pyplot(fig)

    plt.close(fig)


# =========================================================
# 11. Streamlit Dashboard
# =========================================================

st.set_page_config(
    page_title="Speaker Recognition Dashboard",
    page_icon="🎙️",
    layout="wide",
)

st.title("🎙️ Speaker Recognition Dashboard")

st.write(
    "Select algorithms, tune hyperparameters, choose a file "
    "from the Test Dataset, and view prediction results "
    "and visualizations."
)


# =========================================================
# Load data
# =========================================================

try:

    data = load_project_files()

except Exception as error:

    st.error(str(error))

    st.info(
        "Keep app.py in the main project folder and make sure "
        "model_preparation.py has already been run."
    )

    st.stop()


if not METADATA_FILE.exists():

    st.error(
        "test_metadata.csv was not found in the project folder."
    )

    st.stop()


metadata = pd.read_csv(METADATA_FILE)

if not {"filename", "label"}.issubset(metadata.columns):

    st.error(
        "test_metadata.csv must contain filename and label columns."
    )

    st.stop()


metadata = metadata.dropna(
    subset=["filename", "label"]
).reset_index(drop=True)


if metadata.empty:

    st.error(
        "No test audio files were found in test_metadata.csv."
    )

    st.stop()


# =========================================================
# 1. Choose algorithms
# =========================================================

st.header("1. Choose algorithms")

selected_algorithms = st.multiselect(
    "Select one or more algorithms",
    ["KNN", "SVM", "KMeans"],
    default=["KNN", "SVM", "KMeans"],
)

if not selected_algorithms:

    st.warning(
        "Please select at least one algorithm."
    )

    st.stop()


# =========================================================
# 2. Hyperparameters
# =========================================================

st.header("2. Hyperparameters")

col1, col2, col3 = st.columns(3)

settings = {}


with col1:

    st.subheader("KNN")

    settings["knn_neighbors"] = st.number_input(
        "n_neighbors",
        min_value=1,
        max_value=max(1, len(data["y_train"])),
        value=min(5, max(1, len(data["y_train"]))),
        step=1,
        disabled="KNN" not in selected_algorithms,
    )

    settings["knn_weights"] = st.selectbox(
        "weights",
        ["uniform", "distance"],
        disabled="KNN" not in selected_algorithms,
    )

    settings["knn_metric"] = st.selectbox(
        "metric",
        ["minkowski", "euclidean", "manhattan"],
        disabled="KNN" not in selected_algorithms,
    )


with col2:

    st.subheader("SVM")

    settings["svm_kernel"] = st.selectbox(
        "kernel",
        ["rbf", "linear", "poly", "sigmoid"],
        disabled="SVM" not in selected_algorithms,
    )

    settings["svm_c"] = st.select_slider(
        "C",
        options=[0.1, 1.0, 10.0, 50.0, 100.0],
        value=10.0,
        disabled="SVM" not in selected_algorithms,
    )

    settings["svm_gamma"] = st.selectbox(
        "gamma",
        ["scale", "auto", 0.001, 0.01, 0.1, 1.0],
        disabled="SVM" not in selected_algorithms,
    )


with col3:

    st.subheader("KMeans")

    st.caption(
        "n_clusters is set automatically to the number "
        "of speakers in Train."
    )

    settings["kmeans_n_init"] = st.select_slider(
        "n_init",
        options=[5, 10, 15, 20],
        value=10,
        disabled="KMeans" not in selected_algorithms,
    )

    settings["kmeans_max_iter"] = st.select_slider(
        "max_iter",
        options=[100, 200, 300, 500],
        value=300,
        disabled="KMeans" not in selected_algorithms,
    )


# =========================================================
# 3. Select Test audio
# =========================================================

st.header("3. Select an audio file from Test Dataset")

metadata["display_name"] = metadata.apply(
    lambda row: (
        f'{row["label"]} | {row["filename"]}'
    ),
    axis=1,
)

selected_display = st.selectbox(
    "Available test audio files",
    metadata["display_name"].tolist(),
)

selected_row = metadata.loc[
    metadata["display_name"] == selected_display
].iloc[0]


selected_filename = str(
    selected_row["filename"]
)

actual_speaker = str(
    selected_row["label"]
)

st.info(
    f"Actual Speaker: **{actual_speaker}**"
)

st.caption(
    f"Selected file: {selected_filename}"
)


# =========================================================
# Train and predict button
# =========================================================

if st.button(
    "Train selected algorithms and predict",
    type="primary"
):

    with st.spinner(
        "Training selected algorithms and analyzing audio..."
    ):

        try:

            if not ORIGINAL_DATA_DIR.exists():

                raise FileNotFoundError(
                    f"Dataset folder not found: {ORIGINAL_DATA_DIR}"
                )

            audio_path = find_original_audio(
                selected_filename,
                actual_speaker,
            )

            models, mappings, scores, test_predictions = (
                train_selected_models(
                    data,
                    selected_algorithms,
                    settings,
                )
            )

            st.session_state["models"] = models

            st.session_state["mappings"] = mappings

            st.session_state["trained_algorithms"] = (
                selected_algorithms
            )

            results = predict_audio(
                audio_path,
                actual_speaker,
                data,
                models,
                mappings,
            )

            st.success(
                "Prediction completed successfully!"
            )

            st.write(
                f"**Selected file:** `{audio_path}`"
            )

            st.header("4. Speaker Recognition Results")

            st.write(
                f"**Actual Speaker:** `{actual_speaker}`"
            )

            result_rows = []

            for algorithm, result in results.items():

                st.write(
                    f"**{algorithm} Prediction:** "
                    f"`{result['prediction']}`"
                )

                if result["correct"]:

                    st.success(
                        f"{algorithm} Correct: True"
                    )

                else:

                    st.error(
                        f"{algorithm} Correct: False"
                    )

                result_rows.append({

                    "Algorithm": algorithm,

                    "Prediction": result["prediction"],

                    "Correct": result["correct"],

                    "Test Accuracy": (
                        f"{scores[algorithm] * 100:.2f}%"
                    ),
                })

            st.dataframe(
                pd.DataFrame(result_rows),
                use_container_width=True,
                hide_index=True,
            )

            # =============================================
            # 5. Visualization
            # =============================================

            st.header("5. Visualization")

            tab1, tab2, tab3, tab4 = st.tabs([
                "Accuracy Comparison",
                "Confusion Matrix",
                "KMeans Clustering",
                "Audio Analysis",
            ])

            with tab1:

                st.subheader(
                    "Algorithm Accuracy Comparison"
                )

                show_accuracy_chart(scores)

                st.caption(
                    "Accuracy is calculated on the existing "
                    "Test Set using the selected hyperparameters."
                )

            with tab2:

                st.subheader("Confusion Matrices")

                st.caption(
                    "Rows represent actual speakers; columns "
                    "represent predicted speakers."
                )

                show_confusion_matrices(
                    data,
                    test_predictions
                )

            with tab3:

                if "KMeans" in models:

                    st.subheader(
                        "KMeans Clusters using PCA"
                    )

                    show_kmeans_pca(
                        data,
                        models["KMeans"]
                    )

                else:

                    st.info(
                        "Select KMeans to display "
                        "the clustering visualization."
                    )

            with tab4:

                show_audio_visualizations(
                    audio_path
                )

        except Exception as error:

            st.error(
                f"Error: {error}"
            )


# =========================================================
# 12. Unknown Speaker Detection
# =========================================================

st.divider()

st.header("6. Unknown Speaker Detection")

st.write(
    "Upload an external audio recording to check whether "
    "the speaker matches one of the trained speakers."
)


if "models" not in st.session_state:

    st.warning(
        "First train the selected algorithms using "
        "the button above."
    )

else:

    uploaded_file = st.file_uploader(
        "Upload external audio",
        type=["wav", "mp3", "flac", "ogg", "m4a"],
        key="external_audio",
    )

    if uploaded_file is not None:

        st.audio(
            uploaded_file
        )

        if st.button(
            "Identify External Speaker",
            type="primary"
        ):

            with st.spinner(
                "Processing external audio and identifying speaker..."
            ):

                try:

                    external_results = predict_unknown_audio(
                        uploaded_file,
                        data,
                        st.session_state["models"],
                        st.session_state["mappings"],
                    )

                    st.subheader(
                        "External Audio Prediction Results"
                    )

                    for algorithm, result in external_results.items():

                        st.write(
                            f"**{algorithm} Prediction:** "
                            f"`{result['prediction']}`"
                        )

                        if result["is_unknown"]:

                            st.warning(
                                f"{algorithm}: Unknown Speaker"
                            )

                        else:

                            st.success(
                                f"{algorithm}: "
                                f"Matched {result['predicted_speaker']}"
                            )

                        st.caption(
                            f"Distance: {result['distance']:.4f} "
                            f"| Threshold: {result['threshold']:.4f}"
                        )

                except Exception as error:

                    st.error(
                        f"External audio prediction error: {error}"
                    )