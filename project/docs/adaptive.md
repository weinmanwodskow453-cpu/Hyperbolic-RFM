# 联合约束与自适应求解

在 project 目录导入 hyperrfm.weak.adaptive。已有自定义测试空间可直接实现 build(plan)，返回训练与高阶复核两个完整 WeakForm，共享 model、候选测试空间和 trial_basis。帽函数空间可使用下面的接线方式，变量由问题配置提供。

```python
from hyperrfm.weak.adaptive import hat_builder, solve
from hyperrfm.weak.constraints import StateConstraints

build = hat_builder(bounds, cells, model_factory, options, boundary=boundary)

def blocks(view, plan, validating):
    points = sample_factory(plan.samples, validating)
    state = StateConstraints(view, points, tv_limit=budget(points),
                             lower=lower, upper=upper, margin=margin)
    return entropy_factory(view, plan.samples, validating), state

result = solve(build, constraints=blocks, weights=weights, limits=limits,
               target=beta_min, matrix_tol=matrix_tol, residual_tol=residual_tol)
last = result.history[-1]
if result.accepted:
    values = result.form.evaluate(query_points, result.w)
else:
    print(last.flags, last.train, last.check)
```

- model_factory(trial) 根据试探富集次数构造模型，建议固定种子并逐级增加容量。hat_builder 自动缓存当前模型，按 tests 提高层级，按 quadrature 提高体求积阶，复核阶数比训练高一阶。options(space, order, plan) 返回 WeakForm 的关键字参数，包含 flux、初值、边界等，面求积也要随 order 更新。
- sample_factory 返回形状 (时间片数, 节点数, 空间维数+1) 的时空点，最后一列为时间。复核应使用更密或错开的点，samples 增长时更新训练点。默认一维按升序相邻连接，周期时传 periodic=True，多维变差须显式提供 edges 和可选 edge_weights。
- budget 给出标量、逐分量或可广播到 (时间片数, 分量数) 的上界。margin(points, states) 返回 (时间片数, 节点数, 不等式数)，非负表示合格。各块按问题选择，禁用项传 None。熵工厂返回绑定当前 view 的 Entropy 或 None，测试函数须非负。
- weights 与 limits 使用相同的已启用键 entropy、tv、bounds、domain，分别指定正罚权与非负最大违反容差。区间上下界共用 bounds。求解器不会从方程自动推断这些物理量。所有回调须在候选状态上有定义，参与残差的函数须兼容 torch.func.jacrev。
- history 逐轮记录计划、选取规模、内层状态、目标值、审查结果、两组违反量、失败原因及建议动作。最后一轮的动作可能因预算用尽尚未执行。accepted 只表示离散验收通过。

在 project 下运行 python -m unittest -q。test_adaptive.py 提供回调、投影基、雅可比和失败反馈的单元测试。
