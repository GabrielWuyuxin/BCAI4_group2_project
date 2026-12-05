# 预处理与 processed data

`processed_data/source_tables/` 保存最终模型实际读取的六份 CSV。它们与 `data/` 的六份 Excel 数值一致，仅 CSV/Excel 浮点序列化可能有末位差异。`export_raw_tables.py` 可从 raw Excel 重建。

`prepare_correlation.py` 复用原周期对齐算法：取心率和瞳孔 phase=0，匹配随后第一个决策屏幕，历史 reward 为此前所有行为屏幕的 payoff 均值。结果存入 `processed_data/correlation/`，其中同时保留 Paintings/Quotes 数据；报告的六项相关性只用 Paintings。

`split_participants.py` 根据上述可用参与者列表，按 seed=20261120 固定抽出 ceil(20% × 人数) 作为验证集。模型沿用该名单，但各自根据必要变量的缺失情况选择周期。

`model_data.py`、`task1_cv.py`、`task2_cv.py`、`task3_cv.py` 是最终模型共享的实际预处理实现。`prepare_model_data.py` 调用它们导出 46 份模型输入表：七个主模型 × 三个任务条件 × train/validation，共 42 份，另加 Paintings SB 两个补充模型的四份输入表。Task 4 对齐 Task 2 心率和 Task 3 瞳孔周期。

`processed_data/dataset_manifest.json` 逐文件列明特征列、目标、样本量和人数，`dataset_inventory.csv` 提供简表。`train` 文件含 `fold`（1–10），`validation` 文件不含折号；参与者名单另存为 `participant_train_validation_split.json/.csv`。

`trueID`、`cycle`、`half`、`decision_round` 是追踪字段。具体预测特征以 manifest 为准；`quotes` 只在 pooled 模型作为任务指示变量输入。不要把 target 或追踪字段直接加入模型。此处保留标准化前输入，PLSR/MLP 的学习型标准化在训练折内部进行。

最终模型的历史 performance 是此前全部已完成决策屏幕的均值，跨休息连续累计；`post_rest = (half == 2)`。没有采用旧 `task2_heart_20261126` 数据中“半程切换重置历史”的版本。
