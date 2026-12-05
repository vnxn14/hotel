from sklearn.mixture import GaussianMixture

def build_model(n_clusters=4,covariance_type='diag',random_state=42):
    return GaussianMixture(n_components=n_clusters,covariance_type=covariance_type,random_state=random_state,reg_covar=1e-5)
