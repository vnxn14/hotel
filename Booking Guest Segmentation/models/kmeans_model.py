from sklearn.cluster import KMeans

def build_model(n_clusters=4, init='k-means++', n_init=20, random_state=42):
    return KMeans(n_clusters=n_clusters,init=init,n_init=n_init,random_state=random_state)
