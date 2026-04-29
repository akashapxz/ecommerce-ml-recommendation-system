from sklearn.cluster import KMeans

def cluster_data(X):
    model = KMeans(n_clusters=3, random_state=42)
    return model.fit_predict(X)