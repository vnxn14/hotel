from booking_segmentation.booking_clustering import run_booking_models

def tune_booking_models(df,features,k_values=range(2,9),max_fit_rows=8000):
    records=[]
    for k in k_values:
        _,comparison=run_booking_models(df,features,n_clusters=k,algorithms=['K-Means','GMM'],max_fit_rows=max_fit_rows)
        if not comparison.empty:
            comparison=comparison.copy(); comparison['n_clusters']=k; records.extend(comparison.to_dict('records'))
    return records
