# BCAI：报告最终代码与结果

本目录收录报告使用的个人校准相关性分析及 Task 1–4 预测模型。原始数据、最终模型参数、逐条预测和数字指标均随目录提供。

| 目录 | 内容 |
| --- | --- |
| `data/` | 已提供的 raw data，保持原样 |
| `correlation/` | 图 a–f 对应的六个 R 入口、六张原有独立 11 pt PDF、各自统计结果；不再细分子目录 |
| `data_preprocessing/` | raw 转换、周期对齐、历史变量、参与者划分及最终模型样本处理脚本 |
| `data_preprocessing/processed_data/` | 六份中间 CSV、correlation 数据、固定参与者划分，以及各模型的训练集/验证集和 CV 折号 |
| `model_prediction/task1/` | 行为基准：PLSR、简单二次回归 |
| `model_prediction/task2/` | 心率：PLSR、简单二次回归、单隐藏层 MLP；保留现有 Paintings SB 补充分析 |
| `model_prediction/task3/` | 瞳孔 PLSR |
| `model_prediction/task4/` | 心率 + 瞳孔 PLSR |

“简单回归”按项目最终实现保留为二次回归（QR），没有改成另一种线性模型。Task 1 的平方项是历史 performance；Task 2 的平方项是当前探索心率。MLP 为 1 个隐藏层、4 个 tanh 单元。

## 结果入口

每个 task 的 `Task*_10fold_summary.csv` 汇总交叉验证和固定验证集的 RMSE、MAE、R²（Task 4 的汇总在 `Task4_PLSR/` 内）。`verified_metrics.csv` 是由逐条预测核对的统一指标；`cv_fold_metrics.csv` 另列每一折的 RMSE、MAE、R²。主报告的 CV 指标是合并全部 out-of-fold 预测后计算，不是十个折指标的简单平均。

模型子目录保留 `training_cv_predictions.csv`（MLP 为 `grouped_10fold_predictions.csv`）、`validation_predictions.csv`、`comparison.csv`、`coefficients.csv`、成分选择/调参表及适用的 `models.json`。分别训练的 Paintings、Quotes 和 pooled 结果均保留。

回归的 `coefficients.csv` 含原始输入尺度的截距和所有系数，已完整定义拟合模型；MLP 的 `models.json` 含输入/输出标准化参数、全部权重和偏置。可直接用下列预测脚本运行，无需重新训练，也无需额外的 pickle 文件。

Task 1 保留与 Task 2/3 的同样本比较。Task 4 中的 `without_heart` 是原分析使用的历史参考预测，随 `task4/reference/` 保存；不要将它误认为当前独立 Task 1 模型。

## 环境与运行

从本目录执行。最终模型的原环境为 Python 3.12、NumPy 2.3.1、pandas 2.3.1、scikit-learn 1.9.0；R 相关性代码只使用 base R，核验使用 R 4.4.1。

```bash
python -m pip install -r requirements.txt
python -B model_prediction/verify_results.py
Rscript correlation/01_reward_heart.R --check-only
```

其余五个 `0*.R` 同理；不加 `--check-only` 会重新导出该项 PDF。仓库内六张 PDF 是从此前的独立 PDF 原样复制，未重绘。

重新生成 processed data（通常直接使用已附文件即可）：

```bash
python -B data_preprocessing/export_raw_tables.py
python -B data_preprocessing/prepare_correlation.py
python -B data_preprocessing/split_participants.py
python -B data_preprocessing/prepare_model_data.py
```

重新训练各最终模型：

```bash
python -B model_prediction/task1/Task1_Quadratic/fit_quadratic.py
python -B model_prediction/task1/Task1_PLSR/fit_plsr.py
python -B model_prediction/task2/Paintings_SB_prediction/fit_quadratic.py
python -B model_prediction/task2/Task2_PLSR/fit_plsr.py
python -B model_prediction/task2/Task2_MLP_pooled_10fold/fit_mlp.py
python -B model_prediction/task3/Task3_PLSR/fit_plsr.py
python -B model_prediction/task4/Task4_PLSR/fit_plsr.py
```

训练入口可加 `--task paintings`、`--task quotes` 或 `--task pooled`。运行会更新该模型自己的结果；此次整理保留了已有拟合结果。

直接使用已保存模型：

```bash
python -B model_prediction/predict_saved.py --task 2 --model MLP --condition Paintings --input data_preprocessing/processed_data/task2/MLP/Paintings_validation.csv --output predictions_example.csv
```

`--model` 可取 `PLSR`、`Quadratic`、`MLP`，以对应 task 的现有模型为准。默认预测 performance；Task 2 的 Paintings SB 可加 `--target SB`。

## 数据与方法口径

固定验证集按参与者划分，seed 为 **20261120**；训练集的十折参与者分组使用 seed **20261126**。同一参与者不会跨训练/验证，也不会分到多个 CV 折。历史行为均值只用当前探索之前完成的决策屏幕，跨休息连续累计；第一屏目标位于 `decision_round = 2*cycle - 1`。模型样本量按各自缺失值规则保留，不能假设四个 task 逐行相同。

相关性采用 Paintings 的 409 个完整周期、36 人；x 和 y 分别减去各参与者的均值。P 值为参与者聚类 CR1 稳健斜率检验，t 自由度 G−1，未作多重检验校正。这里只收录个人校准版本。

PLSR 的成分数以同一组十折的 OOF RMSE 选择，所报 CV 是原项目的非嵌套 CV。标准化在训练折内完成。所有模型和数字结果保持最终报告版本的统计口径。

`file_manifest.json` 记录文件来源及 SHA-256；`verification.json` 记录本目录数值核验。原项目中的历史 Ridge/Lasso/Transformer、旧的半程重置心率数据与探索性 pooled correlation 未纳入。
