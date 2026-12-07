# Reuse Default File helper functions → GridSearchCV → Select Best Configuration → Evaluate Tuned Model → Save Results → Compare Default vs Tuned

# 这里我建议只调整一个主要 Hyperparameter：var_smoothing，因为这是 GaussianNB 最有代表性的可调整参数。

# 建议 Search Space： 
# param_grid = {
#    "model__var_smoothing": [
#        1e-12, 1e-11, 1e-10,
#        1e-9, 1e-8, 1e-7, 1e-6
#    ]
# }
# var_smoothing 用于数值稳定性，通过向计算中使用的 Variance 加入一个很小的平滑量，避免某些 Features 的 Variance 太小而产生问题。
# 这个 Grid 会测试默认值 1e-9，以及比它更小和更大的数值。

# Tuning 使用 GridSearchCV、StratifiedGroupKFold 和 scoring="f1"