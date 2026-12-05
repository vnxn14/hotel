import numpy as np
from sklearn.metrics import adjusted_rand_score
from sklearn.cluster import KMeans

def kmeans_stability(X,n_clusters=4,repeats=5):
    labels=[]
    for seed in range(repeats):
        model=KMeans(n_clusters=n_clusters,n_init=10,random_state=seed)
        labels.append(model.fit_predict(X))
    scores=[adjusted_rand_score(labels[i],labels[j]) for i in range(len(labels)) for j in range(i+1,len(labels))]
    return float(np.mean(scores)) if scores else float('nan')
