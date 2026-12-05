# Task 2

心率 PLSR、简单二次回归（Paintings_SB_prediction/performance）和单隐藏层 MLP。Paintings_SB_prediction 根目录保留原 SB 补充分析。

总表：`Task2_10fold_summary.csv`。`verified_metrics.csv` 包含合并 OOF 和验证集 RMSE、MAE、R²；`cv_fold_metrics.csv` 逐折列出这些指标。各模型目录保留参数、逐条预测、适用的成分选择表和原始数字结果。

Paintings、Quotes、pooled 均已保存。模型输入和划分位于仓库根目录的 `data_preprocessing/processed_data/`。运行方式见仓库根目录 README。原有 verification/run_manifest 文件是来源分析的历史核验记录；本次打包核验见根目录 `verification.json`。
