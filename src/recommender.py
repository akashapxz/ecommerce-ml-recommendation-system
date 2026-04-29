from sklearn.metrics.pairwise import cosine_similarity

def recommend(df, idx):
    sim = cosine_similarity(df)
    scores = list(enumerate(sim[idx]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)
    return scores[1:6]