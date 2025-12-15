import pandas as pd
import re
import pickle
import joblib
import os
from sklearn.feature_extraction.text import TfidfVectorizer

def clean_text(s):
    if pd.isna(s):
        return ""
    s = str(s).lower()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def main():
    os.makedirs("/model", exist_ok=True)

    anime = pd.read_csv("/app/data/anime.csv")

    # Your dataset columns
    anime["genre"] = anime.get("Genres", "").fillna("").astype(str)
    anime["type"]  = anime.get("Type", "").fillna("").astype(str)
    anime["title"] = anime.get("Name", "").fillna("").astype(str)

    # No Synopsis column in your dataset
    anime["synopsis"] = ""

    # Build combined text
    anime["text"] = (
        anime["genre"] + " " +
        anime["synopsis"] + " " +
        anime["type"]
    ).apply(clean_text)

    # TF-IDF
    tfidf = TfidfVectorizer(
        stop_words="english",
        max_df=0.8,
        min_df=2,
        ngram_range=(1, 2)
    )
    tfidf_matrix = tfidf.fit_transform(anime["text"])

    # Save artifacts
    pickle.dump(tfidf, open("/model/tfidf_vectorizer.pkl","wb"))
    joblib.dump(tfidf_matrix, "/model/tfidf_matrix.joblib")
    anime[["title", "genre"]].to_csv("/model/anime_lookup.csv", index=False)

    print("Training complete — saved to /model")

if __name__ == "__main__":
    main()
