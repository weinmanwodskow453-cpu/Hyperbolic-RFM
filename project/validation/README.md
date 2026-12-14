# 数值验证

## 全部复现与核验

在 project 下运行。推荐新建一个输出位置，避免影响随项目交付的复跑记录。以下 PowerShell 命令使用同一个环境变量。每次完整复跑需选择尚无数据的路径。

```powershell
$env:HYPERRFM_OUTPUT = Join-Path (Get-Location) "output/run-02"
python -m validation.reproduce --jobs 1
python -m validation.verify_results
Remove-Item Env:HYPERRFM_OUTPUT
```

默认按单组顺序执行，指定 --jobs 4 可并行执行四个实验组，内存与计时会受影响。完整批次包括首次全局弱形式 21 组、有限体积提升 18 组、直接 DG 159 组、多模态 415 组。只有全部命令正常退出才生成 logs/manifest.json，记录运行环境、UTC 时间和文件 SHA-256。verify_results 对照清单检查源码和数据，针对已保存的终时场重新计算误差并核对多模态分组均值。改动文件后请另选空目录重跑。下文分组命令适于开发，直接使用原目录会覆盖同名结果，导致已有清单失效。


## 多模态与熵约束对照实验

在 project 目录运行。完整批次覆盖 output/data/mode_results/study.csv 及中网格部分终时场。先前轮次的结果单独保留。运行中请勿启动第二个写入同名文件的批次。

```powershell
python -m unittest -q
python -m validation.final_study --full
python -m validation.mode_report
```

不带 --full 只做单种子 64 单元预跑，写入 pilot.csv。mode_report.py 检查 415 种参数组合和有限值，生成 means.csv、output/figures 下的 mode_tradeoff.pdf 及 mode_profiles.pdf。报告 PDF 为本次复跑的归档快照。

adaptive_modes.ScalarDG 仅用于一维标量 Burgers 与速度为 0.5 的输运，计算域为单位区间。所有选项和算例在 final_study.py 中定义。默认八点训练求积，独立复核用 24 点。固定时刻 0.2，在 8192 个中点计算误差。

| 方法 | 模态与控制 |
|---|---|
| P1、old | 线性、单随机模态，二次熵 |
| multi、adapt | 固定与自适应双随机模态，二次熵 |
| P2、P2adapt | 多项式双模态，固定与自适应，严格熵族 |
| single、family、joint、cubic | 单模态、固定双模态、自适应双模态、自适应三模态，严格熵族 |
| narrow、binary | 在 joint 上分别缩小尺度、整面回退 |
| bank | 在 joint 上启用二阶模态的局部尺度与左右偏移 |
| relaxed、bank_soft | 分别对 joint 与 bank 放宽绝对值熵预算 |

study.csv 每行对应一次求解。train_k 留空表示未启用绝对值熵约束，宽松组按原预算报告实际缺陷。check_k、check_square 均为独立求积，前者还使用交错参数。active 为限制器调用中允许保留高阶模态的比例，switches 为方向换基次数，fallback 为低阶通量权重平均值。balance 对照解析净流入，net_inflow 属性记录数值净流入。seconds 包含初始化和逐步熵复核。means.csv 给出跨种子均值和 L1 样本标准差，单次运行的标准差留空。

## 直接 DG-RFM

在 project 内执行以下命令。批处理按 dg_batch.configs 列出的 159 个配置逐一计算，覆盖同名输出。

```powershell
python -m unittest -q
python -m validation.dg_batch
python -m validation.dg_report
```

快速复核可运行 python -m validation.dg_study fan1 shock1 burg1 --filtered --n 128 --seeds 100 101 102。完整批次包含三档网格、不同种子、宽度对照与双倍网格有限体积控制。结果位于 output/data/dg_results，summary.csv 汇总 JSON，NPZ 保留种子 100、标准宽度的终时场用于画图。图表写入 output/figures。

dg_rfm.ModalDG 直接使用 PyTorch 计算局部归一化 tanh 模态，独立于原全局 WeakForm。初始系数使用单元中心值及零斜率。fv 调用现有 JumpLift 单独作对照，p1 用线性模态，rf 用随机模态，filtered 在 rf 基础上添加保均值二次熵收缩。域为单位区间或单位正方形。非周期边界为常外推，适用于本批次波尚未触边的黎曼问题。系统用逐分量限制和角点可行性检查。熵检查仅覆盖标量。

L1 和 Linf 按守恒变量顺序记录。balance 从实际推进的单元均值计算，扣除已知边界净流入。excess 为逐步二次熵正缺陷空间均值之和，peak 为局部最大值，infeasible 仅开启收缩时计数。k_excess 是一维 Burgers 的独立绝对值熵诊断，worst_k 为最坏参数，见 dg_entropy.py。nonentropy_L1 为到静止膨胀跳跃的距离。seconds 含诊断且 FV 保留全部时间层，不能直接用作等成本比较。

## 间断问题复测

在 project 目录执行。绘图会读取下文首轮实验的 output/data/hybrid 和 output/data/guard 数据。

```powershell
python -m validation.retest
python -m validation.retest --refined
python -m validation.retest --refined --ridge 0 box1 burg1 sod1
python -m validation.retest --refined --ridge 1 box1 burg1 sod1
python -m validation.plot_retest
```

output/data/retest 子目录按种子、系数正则权重、网格倍率命名，fine 后缀表示加密体求积和预测网格中点初值积分。默认网格为 256 或 96×96。--factor 增加每轴单元数，所有预测时间层驻留内存。--seed 可更换随机种子。绘图默认读取 100_0.1_1_fine。报告表格需随参数变化重新核对。

jump_lift.py 的 JumpLift 用 CPU 双精度，initial 接受空间点矩阵，flux_speed 接受以分量为末轴的状态和方向编号，返回同形通量与末轴长为 1 的非负局部波速界。admissible 返回末轴长为 1 的布尔张量。InitialGate 只支持弱形式的特征值调用。adaptive.solve 的 ridge 默认为零；正交化后惩罚对应训练求积下的修正平方范数。

predictor_L1 与 L1 比较终时误差，predictor_residual 与 corrected_residual 比较同一最终训练视图的守恒残差。residual 是更高阶复核的全测试池残差。accepted 仅表示内部验收。初值与预测的离散化误差、全局守恒偏差和终时精度须分别检查。

## 首轮实验

在 project 目录使用已有 pyRFM 环境运行，绘图另需 NumPy 和 Matplotlib。以下顺序生成报告所需数据和图片。

```powershell
python -m unittest -q
python -m validation.benchmarks
python -m validation.benchmarks --hybrid
python -m validation.benchmarks --damped sod1
python -m validation.benchmarks --guard
python -m validation.plot_validation

```

单项调试可用 python -m validation.benchmarks --hybrid burg1。目录 output/data/results、output/data/hybrid、output/data/damped、output/data/guard 对应随机基线、周期混合基、阻尼对照、带初值提升和正性保护的 Sod。重新运行会覆盖同名结果。归档报告不会随新实验自动改写。

JSON 中 L1、L2、Linf 依守恒变量排列，balance 为终时积分减解析初始积分和净流入，使用评估网格中点近似。v_L1 和 p_L1 单独给出原始变量误差，非物理状态下只用于诊断。accepted 与 flags 为内部离散验收结果，最后一次 actions 可能仅为预算耗尽时的建议。NPZ 文件保存绘图子集的终时坐标 z、计算值 u 和参考值 ref。

混合模型只为弱形式实现特征值接口，不能直接用继承的强导数接口。首次实验为单种子、小预算验证，未做网格收敛率或种子统计。
