\# Anime Recommender – MLOps Project 



A content-based anime recommendation system using TF-IDF and KNN, implemented as a complete end-to-end MLOps pipeline. The project covers data exploration, model training, API deployment, and a web interface, all fully containerized using Docker Compose.



The machine learning approach is based on unsupervised learning. Anime metadata such as genres, synopsis (when available), and type are cleaned and transformed into numerical vectors using TF-IDF. Similarity between anime titles is then computed using cosine similarity with a K-Nearest Neighbors approach to generate recommendations.



The system follows a real-world MLOps workflow: data exploration is performed in Jupyter notebooks, model training is executed in an isolated training container using scikit-learn, the trained model is served through a FastAPI service, and recommendations are displayed to users through a Streamlit web interface.



Technologies used in this project include Python, Pandas, NumPy, scikit-learn, FastAPI, Streamlit, Docker, and Docker Compose.





Pipeline ML conteneurisée : Jupyter -> Scikit-learn -> FastAPI -> Streamlit -> Docker Compose



\## Structure

\- notebooks/: exploration and tests

\- ml\_model/: training scripts  (train.py)

\- api/: code FastAPI

\- ui/: app Streamlit

\- model/: saved modeles

\- docker-compose.yml: orchestration


\## How to Run



```bash

docker compose run train

docker compose up --build

