import numpy as np
import pandas as pd
import joblib

from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.cluster import KMeans

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    adjusted_rand_score,
    normalized_mutual_info_score
)


# =====================================
# 1. Load Prepared Data
# =====================================

X_train = joblib.load("X_train_scaled.pkl")
X_test = joblib.load("X_test_scaled.pkl")

y_train = joblib.load("y_train.pkl")
y_test = joblib.load("y_test.pkl")

print("Prepared data loaded successfully!")

number_of_speakers = y_train.nunique()

print("Number of speakers:", number_of_speakers)


# =====================================
# 2. KNN Model
# =====================================

print("\n========== KNN ==========")

knn = KNeighborsClassifier(n_neighbors=5)

knn.fit(X_train, y_train)

knn_predictions = knn.predict(X_test)

knn_accuracy = accuracy_score(y_test, knn_predictions)

knn_f1 = f1_score(
    y_test,
    knn_predictions,
    average="weighted",
    zero_division=0
)

print("KNN Accuracy:", knn_accuracy * 100, "%")
print("KNN Weighted F1:", knn_f1)

joblib.dump(knn, "knn_model.pkl")


# =====================================
# 3. SVM Model
# =====================================

print("\n========== SVM ==========")

svm = SVC(kernel="rbf", C=10, gamma="scale")

svm.fit(X_train, y_train)

svm_predictions = svm.predict(X_test)

svm_accuracy = accuracy_score(y_test, svm_predictions)

svm_f1 = f1_score(
    y_test,
    svm_predictions,
    average="weighted",
    zero_division=0
)

print("SVM Accuracy:", svm_accuracy * 100, "%")
print("SVM Weighted F1:", svm_f1)

joblib.dump(svm, "svm_model.pkl")


# =====================================
# 4. K-Means Model
# =====================================

print("\n========== K-MEANS ==========")

kmeans = KMeans(
    n_clusters=number_of_speakers,
    random_state=42,
    n_init=10
)

# Train K-Means without speaker labels
kmeans.fit(X_train)

# Get training clusters
train_clusters = kmeans.predict(X_train)

# Get testing clusters
test_clusters = kmeans.predict(X_test)


# Map each cluster to its majority speaker
cluster_data = pd.DataFrame({
    "cluster": train_clusters,
    "speaker": np.asarray(y_train)
})

cluster_to_speaker = (
    cluster_data.groupby("cluster")["speaker"]
    .agg(lambda values: values.value_counts().index[0])
    .to_dict()
)

# Convert cluster numbers into speaker names
kmeans_predictions = np.array([
    cluster_to_speaker.get(cluster, "Unknown")
    for cluster in test_clusters
])

# Mapped classification accuracy
kmeans_accuracy = accuracy_score(
    y_test,
    kmeans_predictions
)

# Clustering evaluation metrics
ari = adjusted_rand_score(y_test, test_clusters)

nmi = normalized_mutual_info_score(
    y_test,
    test_clusters
)

print("K-Means Mapped Accuracy:", kmeans_accuracy * 100, "%")
print("K-Means ARI:", ari)
print("K-Means NMI:", nmi)

joblib.dump(kmeans, "kmeans_model.pkl")
joblib.dump(cluster_to_speaker, "cluster_mapping.pkl")


# =====================================
# 5. Compare Models
# =====================================

print("\n========== MODEL COMPARISON ==========")

results = pd.DataFrame({
    "Model": ["KNN", "SVM", "K-Means"],
    "Accuracy (%)": [
        knn_accuracy * 100,
        svm_accuracy * 100,
        kmeans_accuracy * 100
    ]
})

print(results.to_string(index=False))

results.to_csv("model_comparison.csv", index=False)


# =====================================
# 6. Classification Reports
# =====================================

print("\n========== KNN REPORT ==========")
print(classification_report(
    y_test,
    knn_predictions,
    zero_division=0
))

print("\n========== SVM REPORT ==========")
print(classification_report(
    y_test,
    svm_predictions,
    zero_division=0
))

print("\n========== K-MEANS REPORT ==========")
print(classification_report(
    y_test,
    kmeans_predictions,
    zero_division=0
))


# =====================================
# 7. Final Results
# =====================================

print("\n================================")
print("ALL MODELS TRAINED SUCCESSFULLY")
print("================================")

print("Saved files:")
print("1. knn_model.pkl")
print("2. svm_model.pkl")
print("3. kmeans_model.pkl")
print("4. cluster_mapping.pkl")
print("5. model_comparison.csv")