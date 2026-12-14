# Hyperbolic-RFM

随机特征方法在双曲型偏微分方程求解中的应用研究

Random feature methods for hyperbolic conservation laws. This repository includes space-time weak formulations, discontinuous Galerkin solvers, and reproducible benchmarks for transport, inviscid Burgers and compressible Euler equations.

从 [项目使用指南](project/README.md) 开始。可直接运行一维 Burgers 激波或二维线性输运，也可自行提供通量和初值。

- [理论篇](报告/理论篇.pdf) 推导弱形式、随机试探空间、局部 DG 与熵控制。
- [数值验证篇](报告/数值验证篇.pdf) 比较精度、守恒、熵缺陷和计算时间。
- [实验复现](project/validation/README.md) 给出独立运行及文件核验步骤。
- [结果图](project/output/figures/) 与 [原始数据](project/output/data/) 均由验证程序生成。归档 PDF 和对应运行数据一起保留。

从仓库根目录执行以下命令。

```powershell
Set-Location project
python -m pip install -r requirements.txt
python -m examples.burgers
python -m examples.transport
python -m unittest -q
python -m validation.verify_results
```

## Quick start

Run the commands above from the repository root. On Linux or macOS use `cd project` for the first command. The examples write to `project/output/examples/`. The verification command checks the archived results without running the full study. See [experiment instructions](project/validation/README.md) to run the simulations again.

![Burgers shock](project/output/examples/burgers.png)

## 第三方代码 / Third-party code

`project/pyrfm/` 来自 [IFaay/pyRFM](https://github.com/IFaay/pyRFM) 的本地快照。作者信息和版本说明见[来源记录](project/docs/weak.md)。上游安装元数据标注 MIT，核对时 LICENSE 文件为空。本仓库未另行指定项目许可证。

The bundled pyRFM snapshot retains its upstream attribution. The upstream setup metadata lists MIT, but the license file was empty when checked. No project-wide license has been added.
