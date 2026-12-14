# 输出目录

本次交付以 data、figures 和 logs 为准。目录均相对于 project/output。

| 目录 | 内容 |
|---|---|
| data | 四阶段实际复跑的 JSON、CSV、NPZ，合计 613 组配置 |
| figures | 从本次数据绘制的报告插图 |
| examples | 使用指南的演示图和计算结果，不列入 613 组 |
| logs | 各组运行记录、环境、SHA-256 清单、报告数据及核验结果 |
| archive | 整理前的历史数据与旧图，只用于差异对比 |
| interrupted | 中断批次的部分输出，不参与汇总和绘图 |

从 project 运行 python -m validation.verify_results 核对当前完整批次。原始运行清单为 logs/manifest.json，复核摘要为 logs/verified.json。logs/report_tables.csv 按报告表格出现次序记录七张表的数据行，列顺序与对应表头一致，row_id 为归档行号。logs/release.json 记录最终 PDF 摘要及历史对照。另见 [验证说明](../validation/README.md)。
