import kagglehub
from kagglehub import KaggleDatasetAdapter

file_path = "new_data_urls.csv"

df = kagglehub.load_dataset(
    KaggleDatasetAdapter.PANDAS,
    "harisudhan411/phishing-and-legitimate-urls",
    file_path,
)

print("First 5 records:")
print(df.head())
print(df["status"].value_counts())