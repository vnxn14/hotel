# 	Load existing datasets → Prepare GaussianNB Pipeline → Train Default GaussianNB → Evaluate six metrics → Save model and results

#       Function	                Purpose
#       load_datasets()	            读取现有的 cp_train.csv 和 cp_validation.csv
#       build_gnb_pipeline()	    建立 GaussianNB 专用 Preprocessing + Classifier Pipeline
#       evaluate_model()	        统一计算六项 Metrics
#       main()	                    运行 Default Training、Validation Evaluation、Saving

#  Default Model 使用： GaussianNB()

# GaussianNB Model-Specific Pipeline : 
#   Numerical Imputation + Scaling; Categorical Imputation + Dense One-Hot Encoding
# then
#  GaussianNB Training / Tuning / Evaluation

# GaussianNB 需要 Dense Numerical Input。所以 OneHotEncoder 应该设置 sparse_output=False，并且整个 Preprocessing 必须放在 Training Pipeline 里面，避免 Data Leakage。