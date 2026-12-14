# 随机特征方法基础模块

本目录采用 [IFaay/pyRFM](https://github.com/IFaay/pyRFM) 的本地 `pyRFM-master` 快照，包内版本号为 0.1.3。七个模块与本地原文件逐字节一致。`pyrfm/__init__.py` 仅去掉了未引入的 visualizer 导出。上游作者信息保留在文件内。项目自定义的弱形式组装见 [weak_form.py](../hyperrfm/weak/weak_form.py)。

## 本地调用

在仓库根目录执行以下命令，使用当前 Python 环境。

```powershell
Set-Location project
python -m pip install -r requirements.txt
python -m unittest -v
```

在 `project` 下运行脚本即可使用本地包，无需安装同名第三方包。使用涉及 meshio 的网格读写功能时另行安装 `meshio`。

```python
import pyrfm as rf

domain = rf.Line1D(x1=0, x2=1)
model = rf.RFMBase(dim=1, domain=domain, n_hidden=32, n_subdomains=2)
x = domain.in_sample(128, with_boundary=False)
features = model.features(x).cat(dim=1)
print(features.shape)
```

| 文件 | 可复用内容 |
|---|---|
| core.py | RFMBase、STRFMBase、随机特征、单位分解、导数和线性求解 |
| geometry.py | 几何域、组合几何和域内及边界采样 |
| voronoi.py | Voronoi 子域划分 |
| quad.py | GaussQuad、ImplicitQuadrature 等通用数值积分工具 |
| optimize.py | nonlinear_least_square、BatchQR 等优化与线性代数工具 |
| rk.py | RK23、RK45 时间积分 |
| utils.py | 张量分块、拼接等基础工具 |

上游的 compute 默认按行归一化，可能原地修改传入矩阵。需要保留原矩阵时传入副本。测试覆盖本地包路径、简单积分、空间特征和 QR 回代、STC 与 SOV 时空特征及时间导数。其他导出项只检查入口。

## 一阶守恒律与平衡律的时空弱形式

在 project 下使用 `from hyperrfm.weak.weak_form import WeakForm, Face, compact_tests`。约定体积项为状态乘测试时间导数、通量乘测试空间导数、源项乘测试值三项之和，再加初始面、减其他面的外向通量。每个状态分量使用同一组标量测试，通量和源项可耦合所有分量。

```python
form = WeakForm(model, volume, tests, flux, components=m, source=source,
                initial=(initial_rule, u0), faces=faces, metric="h1")
```

| 输入 | 约定 |
|---|---|
| model | STRFMBase 的 dim 为 d，或将时空作为整体的 RFMBase，dim 为 d+1。基在组装时冻结，更改模型后要重建 form |
| volume 和各面 rule | pyRFM 的 QuadratureRule。节点均为完整的 (x1,…,xd,t)，时间在最后。面节点要补齐固定坐标，权重使用面测度 |
| tests | 单点 z 映射到长度 N 的测试向量。可用 compact_tests(centers, radii)，中心形状 (N,d+1)，半径可广播到同形。默认用 vmap 和 jacfwd，或传入 gradient(z) 返回 (N,d+1) |
| flux(xt,u) | 输入 (Q,d+1) 与 (Q,m)，输出 (Q,m,d)。标量和一维时也保留所有轴 |
| source(xt,u)、u0(xt)、lift(xt) | 可选，均返回 (Q,m)。提升项加入体积状态及面迹，初始数据是完整状态 |
| faces | Face(rule, flux) 序列。面回调 (xt,u) 返回 (Q,m)，已含法向的外向通量。初始面由 initial 单独加入，勿重复。终端测试非零时必须提供终端面，通量为 u |
| metric | None 返回普通残差，l2、h1 采用求积 Gram，或传入正定 (N,N) 张量。各状态分量共用同一 Gram |

所有回调使用与节点相同的 dtype 和 device，通量与源项需支持 PyTorch 自动微分。若省略初始或边界项，调用者须确保对应测试迹为零、周期抵消或另有数据约束。紧支撑窗不会自行处理终端或周期性。此接口只装配给定面项，不自动选取数值通量、熵条件或内部双侧迹。

### 对接求解器

系数按分量分块，w 为 (form.size,1)。form.raw(w) 返回 (N,m)，form.residual(w) 按分量拼成列，选定 Gram 时先进行三角求解。form.jacobian(w) 返回相同残差的稠密雅可比，可传 chunk_size 限制每批求导的行数。

- 仅在所有项关于系数为仿射时调用 `A, b = form.linear_system()`，满足 residual(w) = A @ w - b。非线性回调会得到零点线性化，接口不自动判别。使用 `torch.linalg.lstsq(A, b).solution` 可保留指定权重。不要让 STRFMBase.compute 再次按行归一化。
- 非线性求解可用 `w, status = rf.nonlinear_least_square(fcn=form.residual, jac=form.jacobian, x0=w0, method="newton")`。初值及线性化系统须符合上游求解器的维度和秩要求。
- `model.W = form.coefficients(w)` 回填随机特征系数。指定提升项时，完整预测用 `form.evaluate(xt, w)`。当前雅可比和 Gram 采用稠密存储。

## 可选的试探空间正交化

若随机特征近似重复或试探 Gram 病态，在选取测试函数前使用 [trial_basis.py](../hyperrfm/weak/trial_basis.py)。默认构造的 WeakForm 保留原坐标。以下 raw_fit 和 raw_check 为同一冻结模型、同一候选测试对象在两套求积上的完整弱式。

```python
from hyperrfm.weak.stability import adapt
from hyperrfm.weak.audit import audit

fit = raw_fit.orthogonalize()
basis = fit.trial_basis
print(basis.rank, basis.dropped, basis.cutoff, basis.retained_condition)
check = raw_check.with_trial_basis(basis)
print(basis.check(raw_check.P, raw_check.weights))
w0 = fit.P.new_zeros(fit.size, 1)
reduced, selection = adapt(fit, space, w0, target=tau)
# 在 reduced 上求得降维系数 w 后
model.W = reduced.coefficients(w)
report = audit(fit, check, selection, w)
```

直接对按正求积权重平方根缩放的特征矩阵做薄 SVD。保留奇异值严格大于 max(atol, rtol × 最大奇异值) 的方向。默认 atol 为零，rtol 为 sqrt(eps) 与最大矩阵维度乘 eps 中较大者。该阈值可调；尤其是单精度下要记录并检查被截方向。不允许非正权重或空保留空间。

- rank 和 dropped 为每分量的数量。singular_values 是薄谱，宽矩阵的隐式核也计入 dropped。retained_condition 为保留谱的首末比。
- 初值、求解器和雅可比均使用 fit.size 个标量。已有原始 model.W 时用 `basis.project(model.W).T.reshape(-1, 1)` 投影到保留空间。回填前后提升项单独保留；完整预测仍使用 reduced.evaluate。降维坐标上的系数惩罚一般会改变原正则化目标。
- 不要在复核规则上重做 SVD。audit 要求两份弱式和选择结果共享同一变换。orthogonality_fit/check 为保留列加权 Gram 与单位阵的谱差，discarded_fit/check 为被舍弃方向的相对谱范数。超过 matrix_tol 时分别标记 trial_metric、trial_truncation。未启用正交化时这四个字段的零值代表未检测。
- 若复核时试探 Gram 失去正定性，先调用 basis.check 检查原始特征，随后调整求积、覆盖和阈值。体积上的小奇异值不能保证边界迹可忽略。原始 form、模型随机基和上游源码均不随正交化修改。

## 多尺度测试空间与稳定性

[hat_space.py](../hyperrfm/weak/hat_space.py) 提供矩形时空域上的连续分片多线性帽函数。[stability.py](../hyperrfm/weak/stability.py) 负责 Gram 矩阵、离散 Inf-Sup 诊断和候选测试函数选择。下面是接口调用顺序，模型、方程数据、线性化点和稳定性目标由调用方给出。

```python
from hyperrfm.weak.hat_space import HatSpace
from hyperrfm.weak.weak_form import WeakForm
from hyperrfm.weak.stability import adapt

space = HatSpace(bounds, cells, level=level, boundary=modes)
volume = space.quadrature(order=order)
form = WeakForm(model, volume, space, flux, components=m,
                initial=initial, faces=faces, source=source)
reduced, selection = adapt(form, space, w, target=tau, metric="h1",
                           greedy_steps=2, max_tests=budget, chunk_size=32)
print(selection.reason, selection.history)
```

### 空间与积分

- bounds 依次为各空间轴和时间轴的上下界，cells 为对应粗网格单元数。level 为最大二分层数。每层只加入至少一个坐标为新增节点的基，旧基保留原支撑。层次基的总和不要求为一。
- boundary 每个空间方向选 free、periodic、left_zero、right_zero 或 zero（双端为零）。默认 free。时间保留初始迹并去掉终端节点。模式约束的是测试函数，物理边界通量仍由调用方处理。周期轴两端合并，单格周期基为空间常数。
- quadrature 在最细层各单元内部使用张量积 Gauss 规则，避开帽函数的折点。初始面与空间边界仍需单独求积。可另行传入规则，保持同一候选池内所有测试使用相同积分点。提高 order 或另用独立求积验证稳定性。

### 稳定性和富集

- gram(V, weights, D, scales=...) 计算质量矩阵和各方向导数内积，省略 D 得到 L2。正尺度依时间最后的顺序作用于导数。adapt 使用试探 L2 质量矩阵，测试 metric 可取 l2、h1 或传入自定义正定矩阵。每个状态分量共享同一标量测试 Gram。
- inf_sup(B,G,H) 接收未白化的耦合矩阵、测试 Gram 和试探 Gram，可以独立使用完整的分量耦合内积。返回 beta、H 单位最弱方向 direction、数值 rank 和奇异值。欠定或数值缺秩时 beta 为零。Gram 非正定时停止并报错，需检查求积和基相关性，不自动用对角扰动掩盖病态。
- adapt 使用 form.raw_jacobian(w) 避免重复白化。线性问题使用固定耦合，非线性问题只判断当前 w 附近的稳定性，更新状态后应重新检查。直接调用 enrich(B,G,H,levels,target=...) 时，G 为共享标量测试 Gram，B 按分量堆叠，H 对应全部未知量。
- 从第 0 层开始，按最弱方向在正交剩余上的投影增益选择候选。同一测试的各分量一起加入。每轮最多 greedy_steps 次贪心加入，然后补齐最低未完成层。max_tests 按标量测试数计，剩余预算不够补齐整层时也会停止。
- selection.indices 给出保留的标量基下标，history 记录每次的（标量基数，离散稳定常数）。reason 取 target、budget 或 exhausted。仅 target 表示在当前求积和候选空间上达到指定阈值。未达标时可增加层数或预算，另查试探空间和积分精度。
- reduced 是可直接调用 residual、jacobian 或 linear_system 的 WeakForm，已应用选定子空间的 Gram 权重。通过 selection.reached 检查状态后再决定是否用于求解。原始 form 保持不变。

当前实现预组装有限候选池，使用稠密矩阵和 SVD，减少的是最终测试空间维度，不能降低整个候选池的初始内存需求。该诊断不包含熵约束和连续稳定性证明。数学一致性测试见 [test_stability.py](../tests/test_stability.py) 和 [test_characteristic.py](../tests/test_characteristic.py)。

## 选取后的独立求积复核

[audit.py](../hyperrfm/weak/audit.py) 对应理论篇稳定性分析章节的双求积复核。先用原始完整 form 选取测试，在 reduced 上求得系数 w，再固定这些系数复核。使用同一个模型和 HatSpace 实例，不能把 reduced 当作完整候选池。两次体积求积必须不同，初始面和边界面的求积由调用者相应加密。

```python
from hyperrfm.weak.audit import audit

check = WeakForm(model, space.quadrature(order=order+2), space, flux,
                 components=m, initial=check_initial, faces=check_faces, source=source)
report = audit(form, check, selection, w, metric="h1", chunk_size=32)
flags = report.flags(target=tau, matrix_tol=matrix_tol, residual_tol=residual_tol)
```

保持相同的源项、数据、提升、测试梯度和面通量定义。自定义内积时传入 metric=(G_fit,G_check)，均为完整候选池的标量 Gram。线性化点固定为传入的 w，因此非线性问题的 beta_fit 可能不同于选基阶段的历史值。

| 标志 | 检查量与处理 |
|---|---|
| quadrature | 测试及试探 Gram、耦合矩阵的归一化谱差，或完整池两次原始残差在复核对偶范数下的差异过大。先查求积和数据一致性 |
| stability | beta_fit 或 beta_check 低于目标。检查秩和最弱方向，重新富集 |
| test_space | missed_residual 过大。检查未选测试，必要时扩展试探空间后重新求解 |
| fit | selected_residual 过大。检查优化、试探能力和约束相容性 |

matrix_tol 比较参考内积归一化后的矩阵差，residual_tol 为绝对对偶残差阈值，须结合物理尺度给定。check_lower 是相对第二套有限求积的保守下界。pool_residual 的平方等于选中和遗漏残差的平方和。选满候选池时遗漏量自动为零，需另设更丰富的验收空间。空标志仅表示本轮有限检查未发现超限，不能代替收敛证明或熵检验。若复核数据参与调参，最终验收另留独立数据。

## 特征传播方向测试

[characteristic.py](../hyperrfm/weak/characteristic.py) 在 HatSpace 的分量基上增加时空内部的方向测试。保持原来的标量测试调用方式也可以继续使用原有流程。

```python
from hyperrfm.weak.characteristic import CharacteristicSpace, flux_jacobians, graph_gram

# 仅适用于逐点可微通量。已有归一化主部矩阵时直接指定 A_center。
A_center = flux_jacobians(flux, centers, frozen_states)
pool = CharacteristicSpace(space, centers, radii, normals, widths, A_center)
fit = WeakForm(model, volume, pool, flux, components=m, source=source,
               initial=initial, faces=faces).orthogonalize()
check = WeakForm(model, check_volume, pool, flux, components=m, source=source,
                 initial=check_initial, faces=check_faces).with_trial_basis(fit.trial_basis)
G = graph_gram(fit, A_fit)
Gc = graph_gram(check, A_check)
reduced, selected = adapt(fit, pool, w, target=tau, metric=G)
report = audit(fit, check, selected, w, metric=(G, Gc))
```

- centers 为浮点 (K,d+1)，时间最后。radii 可广播到 centers 的形状，正半宽的包络必须落在矩形时空域内。normals 为 (R,d)，自动归一化，避免重复及相反方向。widths 是沿传播方向的相位宽度，可广播到 (K,R,m)。求积由基础空间的 quadrature 或独立规则提供。窄窗需要加密积分。
- A_center 为 (d,m,m) 或 (K,d,m,m)，主部时间系数已归一化。frozen_states 为 (K,m)。每个中心、方向和波族对应一条测试，先按分量排列基础帽函数，再按中心、方向、波速排列方向窗。pool(z) 给出单点标量因子，pool.test_vectors 给出每行的投影向量。复谱、病态特征基会报错；重根的基顺序不保证跨次一致。
- 向量测试下 raw 返回 (N,1)，每行已经投影，预算按向量行计。基础粗层始终保留，方向窗加入第 1 层候选。h1、l2 自动包含投影向量内积；自定义 Gram 需覆盖所有向量行。graph_gram 接受常矩阵或各自求积点的 (Q,d,m,m) 矩阵，计算时间导数加转置主部空间导数的内积，并加 mass 倍质量项（默认 1）。不自动包含低阶项。
- 复核必须共享 pool。若非线性迭代中更新冻结状态，请重建候选空间、弱式和 Gram 后重新选基。候选 Gram 不正定时检查窄窗漏采和线性相关。方向测试允许变号，不能用作熵非负约束。

## 单侧熵约束与独立验收

[entropy.py](../hyperrfm/weak/entropy.py) 在已有求解视图上添加熵约束。守恒部分继续使用选中的测试空间，熵部分另用 HatSpace.nodal() 在最细层重建所有允许的非负节点帽函数。不要使用左特征向量投影或白化后的测试判断熵符号。

```python
from hyperrfm.weak.entropy import Entropy, JointResidual

entropy = Entropy(reduced, entropy_space, parameters, face_fluxes=outward_fluxes)
joint = JointResidual(reduced, entropy, weight=lambda_e)
w, status = rf.nonlinear_least_square(
    fcn=joint.residual, jac=joint.jacobian, x0=w0, method="newton")
train_report = entropy.report(w)
check_entropy = Entropy(check, check_space, check_parameters,
                        face_fluxes=check_outward_fluxes)
check_report = check_entropy.report(w)
```

- 内置 Kružkov 熵要求标量、无源、自治且逐点的通量 f(u)。parameters 是严格递增的有限一维参数，覆盖目标状态范围，复核时加密。程序只在选定参数和求积点检查自治性，适用性由模型提供者确认。
- reduced 和 check 须共享冻结模型和试探变换，均带 initial 数据。按各自熵网格切分求积，所有节点帽函数及初始层均需覆盖，权重为正。周期面仅在迹与通量配对相消时可省略。开放边界须按 WeakForm 中 faces 顺序传入外向熵通量回调，每个回调 (xt,u,k) 返回 (Q,K)，已经包含法向。没有面项时传空元组。
- 系统或平衡律需用 pair=... 显式提供模型熵对。pair(xt,u,k) 返回 (Q,K) 标量熵与 (Q,K,d) 熵通量，k 为长度 K 的向量。含源时还需 entropy_source(xt,u,k) 返回 (Q,K)，采用熵时间导数加散度小于等于熵源的约定。程序不验证凸性、相容性或边界可容许性。
- raw(w) 返回熵弱量 E，非负为容许。violations(w) 返回按测试质量归一化的负部。联合残差的平方和等于守恒残差平方和加 weight 倍平均平方违规。report(w) 返回 maximum、rms、test_index、parameter。最大违规为零时索引无诊断意义。检查优化器状态和两套守恒及熵指标，有限集合上的低违规不保证熵解收敛。
- 参数与状态相等或活动集切换时存在折点，自动微分沿框架的分支约定取值。当前实现存储全参数求积数据及稠密雅可比，内存随测试数与参数数增长。接口及符号测试见 [test_entropy.py](../tests/test_entropy.py)。

## 来源与发布

本地快照的 setup.py 列出 MIT 分类，但 LICENSE 文件为零字节，当前未核实完整授权文本及对应提交。对外分发前请核对该快照适用的授权，保留相应版权声明和许可文本。这里的版本号来自快照，不代表已与远端最新版本同步。
