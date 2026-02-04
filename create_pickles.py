import pandas as pd
import pickle

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ----------------------------
# 1. Load dataset
# ----------------------------
# CHANGE THIS PATH to your dataset
df = pd.read_csv("movies_metadata.csv")

# Ensure required column exists
# Common columns: overview / tags / description
if "overview" not in df.columns:
    raise ValueError("Dataset must contain an 'overview' column")

df["overview"] = df["overview"].fillna("")

# ----------------------------
# 2. TF-IDF Vectorization
# ----------------------------
tfidf = TfidfVectorizer(
    stop_words="english",
    max_features=5000
)

tfidf_matrix = tfidf.fit_transform(df["overview"])

# ----------------------------
# 3. Create title → index mapping
# ----------------------------
indices = pd.Series(df.index, index=df["title"]).drop_duplicates()

# ----------------------------
# 4. Save pickle files
# ----------------------------
with open("df.pkl", "wb") as f:
    pickle.dump(df, f)

with open("tfidf.pkl", "wb") as f:
    pickle.dump(tfidf, f)

with open("tfidf_matrix.pkl", "wb") as f:
    pickle.dump(tfidf_matrix, f)

with open("indices.pkl", "wb") as f:
    pickle.dump(indices, f)

print("✅ Pickle files created successfully!")
