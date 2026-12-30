# Hybrid Movie Recommendation System

A movie recommender that combines content-based filtering (TF-IDF over genres + cosine similarity) with collaborative filtering (SVD matrix factorisation), served through a Streamlit app. The final score of a candidate movie is `0.6 × content_similarity + 0.4 × (predicted_rating / 5)`.

## Results

From `src/evaluation.py` (SVD trained on an 80/20 split, `random_state=42`, top-10 lists, relevance threshold 3.5):

| Metric | Value |
| --- | --- |
| RMSE | 0.8807 |
| MAE | 0.6766 |
| Precision@10 | 0.6290 |
| Recall@10 | 0.6559 |
| F1@10 | 0.6422 |

## Data

MovieLens (small): 9,742 movies and 100,836 ratings, in `data/raw/movies.csv` and `data/raw/ratings.csv`. Both files are included.

## How it works

- `src/data_processing.py` - loads the CSVs and turns `Action|Comedy` genres into space-separated tokens.
- `src/content_based.py` - TF-IDF over the genre string, cosine similarity between all movies; given a movie title it returns the 10 most similar titles.
- `src/collaborative.py` - SVD (Surprise) trained on the full ratings table; predicts the rating a user would give a movie.
- `src/hybrid_model.py` - takes the content-based candidates, predicts a rating for each with SVD, and ranks them by the weighted final score.
- `src/evaluation.py` - RMSE, MAE, precision@10, recall@10 and F1@10 for the collaborative model.
- `src/app.py` - Streamlit UI: pick a user id and a movie you liked, get the top 10 recommendations with match score and predicted rating.
- `src/notebooke.ipynb` - the exploration notebook the project started from.

## Run it

```
pip install -r requirements.txt
```

Evaluate the model:

```
python src/evaluation.py
```

Launch the app (run from the project root so the relative data paths resolve):

```
streamlit run src/app.py
```

## Notes

`scikit-surprise` needs a C compiler at install time on some platforms. If it fails to build, install it from a wheel for your Python version.
