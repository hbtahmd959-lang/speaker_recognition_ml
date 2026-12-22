import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer


# =====================================
# 1. Load Features Dataset
# =====================================

DATASET_FILE = "features.csv"

df = pd.read_csv(DATASET_FILE)

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)


# =====================================
# 2. Separate Features and Labels
# =====================================

# Remove filename because it is not a numerical feature
X = df.drop(columns=["filename", "label"])

# Speaker names
#y = df["label"]
# Normalize speaker names
df["label"] = df["label"].astype(str).str.replace(
    r"^Speaker_?(\d+)$",
    r"Speaker_\1",
    regex=True
)

y = df["label"]

print("\nNumber of features:", X.shape[1])
print("Number of speakers:", y.nunique())

print("\nSpeaker distribution:")
print(y.value_counts())


# # =====================================
# # 3. Handle Missing Values
# # =====================================

# imputer = SimpleImputer(strategy="median")

# X = pd.DataFrame(
#     imputer.fit_transform(X),
#     columns=X.columns
# )


# # =====================================
# # 4. Split Training and Testing Data
# # =====================================

# X_train, X_test, y_train, y_test = train_test_split(
#     X,
#     y,
#     test_size=0.2,
#     random_state=42,
#     stratify=y
# )

# print("\nTraining samples:", len(X_train))
# print("Testing samples:", len(X_test))


# # =====================================
# # 5. Feature Scaling
# # =====================================

# scaler = StandardScaler()

# X_train_scaled = scaler.fit_transform(X_train)

# X_test_scaled = scaler.transform(X_test)
# =====================================
# 3. Split Training and Testing Data
# =====================================

# X_train, X_test, y_train, y_test = train_test_split(
#     X,
#     y,
#     test_size=0.2,
#     random_state=42,
#     stratify=y
# )
X_train, X_test, y_train, y_test, filenames_train, filenames_test = train_test_split(
    X,
    y,
    df["filename"],
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Save test audio information
test_metadata = pd.DataFrame({
    "filename": filenames_test,
    "label": y_test.values
})

test_metadata.to_csv("test_metadata.csv", index=False)

# =====================================
# 4. Handle Missing Values
# =====================================

imputer = SimpleImputer(strategy="median")

X_train = pd.DataFrame(
    imputer.fit_transform(X_train),
    columns=X.columns
)

X_test = pd.DataFrame(
    imputer.transform(X_test),
    columns=X.columns
)


# =====================================
# 5. Feature Scaling
# =====================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_test_scaled = scaler.transform(X_test)

# =====================================
# 6. Save Prepared Data
# =====================================

joblib.dump(scaler, "scaler.pkl")
joblib.dump(imputer, "imputer.pkl")

joblib.dump(X_train.columns.tolist(), "feature_columns.pkl")

joblib.dump(X_train_scaled, "X_train_scaled.pkl")
joblib.dump(X_test_scaled, "X_test_scaled.pkl")

joblib.dump(y_train, "y_train.pkl")
joblib.dump(y_test, "y_test.pkl")


# =====================================
# 7. Final Results
# =====================================

print("\n=================================")
print("DATA PREPARATION COMPLETED")
print("=================================")

print("Training data shape:", X_train_scaled.shape)
print("Testing data shape:", X_test_scaled.shape)

print("\nSaved files:")
print("1. scaler.pkl")
print("2. imputer.pkl")
print("3. feature_columns.pkl")
print("4. X_train_scaled.pkl")
print("5. X_test_scaled.pkl")
print("6. y_train.pkl")
print("7. y_test.pkl")