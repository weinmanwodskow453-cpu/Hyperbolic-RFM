# 双曲守恒律求解器使用指南

从仓库根目录进入 `project`。下文均从这里运行，Python 会使用随项目提供的 `pyrfm`。无需下载参考论文或安装同名第三方库。

## 1. 安装与第一次运行

```powershell
Set-Location project
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest -q
python -m examples.burgers --cells 128 --time 0.2
python -m examples.transport
```

若已进入 project，跳过第一行。已有 Python 环境可跳过创建与激活步骤。Windows 限制脚本执行时可直接用 .\.venv\Scripts\python.exe 替换 python。实验环境与依赖版本见 [运行清单](output/logs/manifest.json)。PyTorch 在 Python 3.14 上可能提示 torch.jit.script 的兼容性警告。

- [一维示例](examples/burgers.py) 输出 [激波图](output/examples/burgers.png) 和 [CSV](output/examples/burgers.csv)，列为 x、数值解、解析解。
- [二维示例](examples/transport.py) 输出 [输运图](output/examples/transport.png) 和 transport.pt，含坐标、终时数值解、参考解与时间。
- 两例都可在无图形界面环境运行。重复运行会覆盖同名文件。默认路径以项目为准，可设置环境变量 HYPERRFM_OUTPUT 另存结果。

## 2. 根据方程选择入口

| 方程和数据 | 调用入口 | 范围 |
|---|---|---|
| 一维无黏 Burgers 或速度 0.5 的线性输运 | [ScalarDG](hyperrfm/dg/adaptive_modes.py) | NumPy，单位区间，多模态及标量熵控制 |
| 自定义一、二维齐次守恒律，包括 Euler | [ModalDG](hyperrfm/dg/dg_rfm.py) | PyTorch，单位区间或正方形，自定义通量与波速 |
| 带源项、显式边界面或全局时空试探空间 | [WeakForm](hyperrfm/weak/weak_form.py) | 用户提供体积与面求积、测试空间、初边值与通量 |

DG 接口的 periodic=True 对所有空间方向采用周期边界，False 采用常外推。给定随时间变化的入流、反射壁或其他边界需要专门处理。默认没有自动推断物理边界、状态单位或源项。

## 3. 用自己的初值求解 Burgers

求解 u_t + (u²/2)_x = 0。以下代码可直接在 project 下的 Python 中运行。

```python
import numpy as np
from hyperrfm.dg.adaptive_modes import ScalarDG

def initial(x):
    return 0.4 + 0.3 * np.sin(2 * np.pi * x)

solver = ScalarDG(128, p=2, seed=100, periodic=True,
                  adaptive=True, entropy="square")
solver.solve(initial, T=0.3, cfl=0.1)
x = (np.arange(1000) + 0.5) / 1000
u = solver.evaluate(x)
mass_error = (solver.U[:, 0] - solver.start).mean() - solver.net_inflow
print(u.min(), u.max(), mass_error, solver.independent[1:].max())
```

initial 接收形状 (N,) 的中心点并返回同形有限实数数组。采样点须在 [0,1]。solve 从初值推进到 T，重复调用会重新初始化。evaluate 获取终时解，U[:,0] 是单元均值，其他列是局部模态系数。域 [a,b] 可令 x=a+(b-a)y，并将求解终时设为物理时间除以 b-a，取值时也要将物理坐标换回 y。

- p 为 1、2 或 3，不计常数项。width=0 给出多项式基，默认 1。linear=True 切换为速度 0.5 的输运。其他速度请用下一节。
- 建议先以 p=1 或 p=2、adaptive=True、entropy="square" 观察误差。bank=True 要求 p=2、adaptive=True 且 width>0。
- entropy="family" 对二次熵及 count 个绝对值熵施加约束，默认 count=17，范围 [-1,1]。若解超出该范围，有限熵参数可能覆盖不足。relax=0 为严格预算，增大可减小过度耗散。entropy="off" 仍计算诊断。
- excess 是训练正熵缺陷的累计空间均值，independent 使用另一组参数和更高阶求积。第 0 项为二次熵。默认训练参数与复核参数交错，自定义 count 后可能有重合。
- 遇到不稳定或熵预算不可行时，先检查边界、波速和初值，减小 cfl 并加密网格。不要仅凭内部残差小判定精度。

## 4. 自定义方向通量

求解 U_t + Σ_j ∂_j F_j(U) = 0。以下用任意常速度举例。

```python
import torch
from hyperrfm.dg.dg_rfm import ModalDG

def flux_speed(u, axis):
    speed = -0.8
    return speed * u, torch.full_like(u[..., :1], abs(speed))

def initial(x):
    return torch.sin(2 * torch.pi * x[:, :1])

dg = ModalDG(1, 80, flux_speed, periodic=True, seed=100)
dg.solve(initial, 0.2, cfl=0.18)
points = torch.tensor([[0.25], [0.75]], dtype=torch.float64)
print(dg.evaluate(points))
```

- d 为 1 或 2，n 为每轴单元数。初值参数 x 的形状是 (n**d,d)，返回 (n**d,m)，标量也须保留末轴。请用 CPU float64。
- flux_speed 的 u 形状是 (...,m)。axis 从 0 开始；返回同形方向通量及 (...,1) 的非负特征速度上界，后者用于界面耗散和步长。二维改为按 axis 选择速度，完整示例见 examples/transport.py。
- 对 Euler，按密度、各方向动量、总能量排列。可复用 [参考实现](validation/dg_study.py) 的方向通量和状态检查逻辑。physical(u) 应返回 (...,1) 布尔值，检查密度和压力。系统不启用内置标量熵收缩。
- 自定义标量二次熵时提供 entropy_potential(u,axis)，表示 uF_j(u)−q_j(u)，其中 q'_j=uF'_j。设 entropy_filter=True 后还要检查 infeasible 和 entropy_excess。
- evaluate 输入 (采样数,d) 的域内张量，返回 (采样数,m)。运行后的 dg.U[0] 是均值，dg.U[1:] 是方向模态。

## 5. 时空弱形式及验收

[弱形式接口](docs/weak.md) 解释求积、试探空间和测试选择；[自适应接口](docs/adaptive.md) 说明 solve 的回调及失败标记。可查看 [完整组装示例](validation/benchmarks.py) 的 run 函数。WeakForm 的通量形状为 (Q,m,d)，与直接 DG 的方向回调不同。

正式使用前，固定其他参数，将网格从 N 加密到 2N，比较同一组位置的终时解、总量平衡、物理域和熵缺陷。再换随机种子。若使用全局弱形式，先检查 result.accepted，失败时用 result.history[-1].flags 定位原因。示例中的解析解只用于比较。

## 6. 目录和实验

| 路径 | 用途 |
|---|---|
| hyperrfm/dg | 局部 DG、熵审查、有限体积提升 |
| hyperrfm/weak | 时空弱形式、约束、试探与测试空间、稳定性审查 |
| pyrfm | 本地 pyRFM 依赖，来源与授权说明见 docs/weak.md |
| examples、tests | 最小调用示例与自动化测试 |
| [validation](validation/README.md) | 数值验证、对照实验、汇总及绘图 |
| output/data、output/figures | 正式实验数据及报告图表 |
| output/examples、output/logs | 示例结果、运行与校验记录 |

[理论篇](../报告/理论篇.pdf) · [数值验证篇](../报告/数值验证篇.pdf) · [完整复跑说明](validation/README.md)
