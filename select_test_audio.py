import pandas as pd

# Load test metadata
df = pd.read_csv("test_metadata.csv")

# Display available test audio files
print("\nAvailable test audio files:\n")

for index, row in df.iterrows():
    print(
        index,
        "| Speaker:",
        row["label"],
        "| File:",
        row["filename"]
    )

# Select one test audio
choice = int(input("\nEnter file number: "))

selected = df.iloc[choice]

print("\nSelected audio:")
print("Speaker:", selected["label"])
print("File:", selected["filename"])