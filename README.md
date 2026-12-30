# Analyze1 · 分析程序

用于白光扫描干涉数据重建、平面分析和台阶分析的 Windows 桌面程序。界面基于 PySide6，数值计算使用 NumPy/SciPy/FINUFFT，二维和三维显示使用 Matplotlib 与 PyVista。运行时不需要安装 MetroPro，也不调用原厂 EXE/DLL 计算。

当前版本 **v0.1.16**。点击“检查更新”可从 GitHub 获取正式版。版本接口返回 HTTP 403 或 429 时，程序改从同一仓库的正式发布页查询。下载支持断点续传和 SHA-256 校验。重心版的步长图用实线显示有效估计，用虚线显示预测。GFDA 的抗振改善仍待实测验收，项目未取得计量精度认证。

## 下载与安装

从 [GitHub 最新正式版](https://github.com/Luomou1/Analyze1/releases/latest) 下载安装包。安装包适用于 Windows 10 1809 及以上和 Windows 11 x64，包含 Python 运行环境。安装时可选择目录，也可从程序内检查更新。

在“算法与运行”中选择 **v8.3.1-重心·暗区ARMA(1,1)**、**v8.3.1-重心·ARMA(2,1)重估**、**ARMA(2,1)重估-阻尼更新版**、**v8.3.1-重心改进版** 或 **V8.3.1 BridgeV2 重心**，程序用 NumPy 和 SciPy 原生重建。公共 K0 填 `0` 时自动计算，填正数时使用手动值，单位为 rad/μm。峰值版仍需本机 MATLAB。

“重心版诊断”有十一项视图。扫描位置偏差只画有效帧，首尾预测在“首尾延拓与有效轨迹”中单独标注。步长图和 Origin 导出按后一帧编号显示全部相邻间隔，预测不计入误差统计。改进版保留初始化间隔。两个 ARMA 版本只在独立条纹段间出现暗区时，使用联合优化后的有效步长预测暗区和交界间隔。日志会标明实际使用的模型和区间。详见[帧间隔算法备忘](FDA_Antivib/docs/重心版帧间隔算法备忘.md)。

“扫描路线对比”和“重心版诊断”都能选择保存位置，导出可编辑的 Origin 工程。导出需要本机安装 Origin，并在 Origin 用户文件夹中放置 `Y轴折线.otpu`。曲线宽度为 2 pt，只有图上的坐标轴和图例使用英文。未安装 Origin 时仍可重建和查看诊断图。

## 从源码运行

已在 Windows / Python 3.11 环境验证；项目声明 Python >=3.11。以下命令在 PowerShell 中执行，虚拟环境无需激活：

```powershell
git clone https://github.com/Luomou1/Analyze1.git
cd Analyze1
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e './FDA_Antivib'
cd FDA_Antivib
..\.venv\Scripts\python.exe main.py
```

依赖以 [pyproject.toml](FDA_Antivib/pyproject.toml) 为准。若要从源码导出 Origin 工程，在同一环境运行 `python -m pip install originpro`。三维窗口需要可用的 OpenGL 图形环境，无头测试结果不代表所有显卡上的显示兼容性。大型扫描会同时占用图像立方体、计算中间数组和全分辨率三维网格的内存。

## 基本操作与单位

选择同一次扫描的图像目录，支持 JPG、TIF/TIFF、PNG、BMP。按采集格式选择强度模式，正确填写扫描步长；单位为 **μm**，例如 50 nm 输入 `0.05`。不要把相机位深、12 位左对齐和普通 16 位数据混用。

选择重建工作流后开始分析，查看高度图、三维图与像素频谱，按需导出结果。公共 K0 预览不是正式计算的必需步骤。普通模式自动确认有效扫描范围；GFDA 保留全部采集帧。输出高度单位为 **nm**，无效点保留为 NaN。

平面和台阶分析是独立入口，支持去形状、尖峰排除、补洞、空间/频率滤波、区域测量和报告导出。频率滤波及部分高级拟合需要样品面横向标定，单位为 **μm/pixel**，与轴向扫描步长不同。台阶可选三点调平；框选均值差不依赖显示分层标签。

## 重建模式

| 模式 | 输出与适用说明 |
| --- | --- |
| Normal | 相位斜率高度，提供基础 FDA 重建。 |
| High | 独立相位偏差直方图、局部载频细化与区域残差处理。 |
| High1G | 公共 K0 相位高度和整数级次选择，不执行区域连接；名称为本项目定义。 |
| High 2G | 整数相位域区域连接，当前为单材料、无色散标定路径。 |
| V8.3.1 BridgeV2 峰值 | 以有效像素的插值峰均值估计公共 K0，使用全部扫描帧。 |
| V8.3.1 BridgeV2 重心 | 以扣除底噪后的连续主瓣功率重心估计公共 K0，使用全部扫描帧。 |
| v8.3.1-重心改进版 | 以相邻帧间隔为变量。保留 AR(2) 预测并排除不足 6 帧的孤立段，暗区及交界处使用初始化间隔。 |
| v8.3.1-重心·暗区ARMA(1,1) | 保留改进版的 AR(2) 初始化，联合优化结束后拟合 ARMA(1,1) 预测暗区。 |
| v8.3.1-重心·ARMA(2,1)重估 | 从初始化开始以 ARMA(2,1) 处理帧间隔，联合优化后重估系数预测暗区。 |
| ARMA(2,1)重估-阻尼更新版 | 保留原版初始化和暗区重估。联合优化时，完整接受更新后阻尼减半，缩短更新后阻尼加倍。两版最多更新 120 次。 |
| GFDA（实验） | 初始 FDA/High 2G、扫描运动估计、非均匀频谱与 High 2G 输出。 |
| GFDA-Metro（实验） | Metro 局部 High2G 初始尺度、完整帧运动估计与联合非均匀重建；与现有 GFDA 并列。 |

GFDA 需要足够空间条纹，当前只支持共同轴向正向扫描及相邻相位增量小于半周期的适用域。错误的名义步长不会自动校正；低调制度、饱和、秩亏或不可观测扫描可能报错。两组实测中 High 2G 的调平 Sq 约为 3.135/3.042 nm，当前 GFDA 约为 3.037/3.055 nm，尚不能认定有效改善。研究原型的结果、否决方案及后续验收条件见交接文档。

## 文档与目录

[详细使用说明与算法边界](FDA_Antivib/README.md) 包含 K0、解包裹、GFDA 校正、表面分析参数及原厂对照范围。[GFDA 研究交接](FDA_Antivib/docs/GFDA_交接_2026-09-24.md) 记录实测、失败方案、证据路径和待办；[v0.1.5 发布与维护交接](FDA_Antivib/docs/RELEASE_HANDOFF_v0.1.5.md) 记录发布范围、验证与维护方法。

```text
FDA_Antivib/
  main.py              桌面程序入口
  app/gui/             窗口、控件与后台任务
  app/pipeline/        输入、扫描范围、会话与导出
  app/reconstruction/  FDA、High、High1G、High 2G、GFDA
  app/plotting/        二维/三维绘图
  docs/                设计记录和交接文档
  packaging/           PyInstaller 与 Inno Setup 配置
  scripts/             构建、发布和辅助脚本
```

源码包含两份 BridgeV2 MATLAB 内核和桌面运行依赖。原始扫描、离线研究脚本和本机样品目录清单不随安装包发布。

## 本地启动核验

从 `FDA_Antivib` 目录可检查桌面依赖及重建模块导入。

```powershell
$env:QT_QPA_PLATFORM = 'offscreen'
$env:PYVISTA_OFF_SCREEN = 'true'
..\.venv\Scripts\python.exe main.py --smoke-test-imports
```

正常打开桌面时使用系统图形环境。以交互方式选择工作流和样品的说明在 [使用手册](FDA_Antivib/README.md)。

## 构建 Windows 安装包

构建需要 PowerShell 7、PyInstaller 和 Inno Setup 6，`python` 应指向已安装项目依赖的环境。从 `FDA_Antivib` 执行：

```powershell
python -m pip install pyinstaller originpro
pwsh -File scripts/build_windows_exe.ps1
```

脚本生成 `dist/分析程序/`，执行 `--smoke-test-imports` 和 `--smoke-test-bridgev2-centroid` 检查，再生成 `dist/installer/分析程序-0.1.16-setup.exe`。用户只需运行这一个安装包。免安装运行时请保留 `分析程序.exe` 和同级的 `_internal` 文件夹。

上传时使用英文文件名 `AnalysisProgram-0.1.16-setup.exe`。新版本同步更新 `app/__init__.py` 和 `pyproject.toml`，完成测试、源码提交与标签后上传安装包，并核对远端大小和 SHA-256。

## 问题反馈与许可状态

请在 [Issues](https://github.com/Luomou1/Analyze1/issues) 提供程序版本、Windows 版本、模式、步长/位深、复现操作及日志；数值问题还需注明掩膜、调平和滤波设置。提交可共享的最小样例时请保留采集参数。

仓库当前未提供 LICENSE 文件，不应推定为采用某种开源许可证；第三方依赖的许可分别以各自项目为准。
