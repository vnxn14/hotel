import numpy as np
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

def evaluate_clustering(X, labels, sample_size=5000, random_state=42):
    labels=np.asarray(labels)
    unique=np.unique(labels)
    if len(unique)<2 or len(unique)>=len(labels):
        return {'silhouette':np.nan,'davies_bouldin':np.nan,'calinski_harabasz':np.nan}
    if len(labels)>sample_size:
        rng=np.random.default_rng(random_state); idx=rng.choice(len(labels),sample_size,replace=False)
        X_eval=X[idx] if hasattr(X,'__getitem__') else X
        y_eval=labels[idx]
    else: X_eval=X; y_eval=labels
    return {'silhouette':float(silhouette_score(X_eval,y_eval)),
            'davies_bouldin':float(davies_bouldin_score(X_eval.toarray() if hasattr(X_eval,'toarray') else X_eval,y_eval)),
            'calinski_harabasz':float(calinski_harabasz_score(X_eval.toarray() if hasattr(X_eval,'toarray') else X_eval,y_eval))}
