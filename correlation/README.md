# 六项个人校准相关性

所有文件平放。每项包含独立 R 入口、原有 11 pt 小 PDF 和数值统计 CSV；共同计算函数位于 `within_person.R`，只实现个人内中心化版本。

| 原图 | 文件前缀 | x → y | 图中斜率 | 图中 P |
| --- | --- | --- | --- | --- |
| a | 01_reward_heart | Prior mean reward → Exploration heart rate | -0.1937 | 0.000552 |
| b | 02_heart_performance | Exploration heart rate → Next-screen performance | -0.8292 | 0.000128 |
| c | 03_heart_pupil | Exploration heart rate → Exploration pupil size | 0.1402 | 0.00013 |
| d | 04_reward_pupil | Prior mean reward → Exploration pupil size | -0.0186 | 0.504 |
| e | 05_pupil_performance | Exploration pupil size → Next-screen performance | -0.4094 | 0.296 |
| f | 06_heart_SB | Exploration heart rate → Next-screen SB | -0.0800 | 0.00000466 |

六项均为 Paintings、409 个周期、36 位参与者，x/y 分别减去各人的均值。斜率由中心化变量计算；P 为参与者聚类 CR1 标准误对应的双侧 t 检验，df=35。CSV 同时提供 Pearson r、斜率、稳健标准误与未四舍五入的 P。

```bash
Rscript correlation/01_reward_heart.R --check-only
Rscript correlation/01_reward_heart.R --output-dir=correlation
```

第一条只重算统计，第二条重算并输出 PDF，其余五个入口同理。默认输出到脚本所在目录。PDF 已从原 `output/pdf/figures_11pt/` 原样复制；重新导出的字体外观可能随系统字体变化。
