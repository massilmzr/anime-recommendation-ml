from fastapi import FastAPI
import pandas as pd
import pickle, joblib
from sklearn.metrics.pairwise import linear_kernel

app = FastAPI(title="Anime Recommender API")

tfidf = pickle.load(open("/app/model/tfidf_vectorizer.pkl","rb"))
tfidf_matrix = joblib.load("/app/model/tfidf_matrix.joblib")
lookup = pd.read_csv("/app/model/anime_lookup.csv")

@app.get("/recommend/{title}")
def recommend(title: str, topn: int = 5):
    title = title.lower()

    matches = lookup[lookup["title"].str.lower() == title]
    if matches.empty:
        return {"error": f"'{title}' not found."}

    idx = matches.index[0]
    sim = linear_kernel(tfidf_matrix[idx], tfidf_matrix).flatten()

    top_idx = sim.argsort()[:-topn-2:-1][1:]
    recs = lookup.iloc[top_idx]["title"].tolist()

    return {"input": title, "recommendations": recs}
