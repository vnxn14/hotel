from sklearn.cluster import AgglomerativeClustering

def build_model(n_clusters=4,linkage='ward'):
    return AgglomerativeClustering(n_clusters=n_clusters,linkage=linkage)
