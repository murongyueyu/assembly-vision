# B任务卡：深度检测自动化（老师第②项，2026-12-03）

本轮**只做B模块**（AGENTS §0）。做完收尾即停，不做紧固性（长度+角度路线）、不做A/C/D/E/F/G。

## 开工基线（2026-12-03 实测核对）

- 本机：分支 `codex/f-ui6-delivery`，HEAD `a19a38f78d1a55da12c3e5c8c15ed4548bb809a1`；工作区已有他人未提交改动（app.py / tray_observer.py / pipeline.py / opencv_renderer.py / run_all.py / 3 个测试），**不碰、不回滚**。
- 解释器：`D:\02_DevTools\Python\miniconda\envs\yolov11\python.exe`（AGENTS 写的 `D:\miniconda\...` 不存在）。
- Pi 只读拉回目录：`ai_测试工具/B深度自动化/pi_pull_20261203/`（Pi 上 pipeline.py sha256 `aa33b0f3…09e`、depth.py `1662e19a…c31`、auto_height.yaml `7aec4200…204`）。Pi 无 git，当时无 python 进程在跑，D435 为 USB 2.0/3 总线 Bus 002（枚举到，速率待开流时确认）。
- 与 Pi 差异：
  - `core/depth.py`、`config/depth_d435.yaml`：**与本机逐字相同**（仅换行符 CRLF/LF 不同）→ B 核心无漂移。
  - `integration.py`（~392 行差）：Pi 已有分阶段 `height_stages`（column 长度法 / cap 高度法 `auto_zone`），本机没有。
  - `pipeline.py`（~708 行差）：Pi 有 `_auto_height_tick/_auto_height_measure`、`_auto_length_tick` 等；本机没有。
  - `config/auto_height.yaml`：仅 Pi 有（固定框 `target_zone [411,336,16,16]`、`reference_rect [475,310,45,45]`、hold 2s）。
  - `app.py`：差约 110 行。
- **顶盖范围冲突（待用户裁定，不自选）**：Pi `abcde_integration_pi_ui6_candidate.yaml` cap = 基线 68.5、容差 ±3 → **65.500～71.500**（11-05 用户放宽）；本机 `abcde_integration_height_3mm_candidate.yaml` = **65.025～68.500**（10-22 上限 68.5）。

## 本轮改动范围

可直接改（B 落点）：
- `assemvision/core/depth.py`：新增纯函数（局部平面拟合 / 环形参考面 / 位置修正 / 空洞与离群剔除 / 无效→未知）及自动测区高度测量接口；**不改既有 `NativeHeightEstimator.measure` 的行为**（旧调用方数值不变）。
- `calib/c5_assembly_baseline.py`：位置网格重复性采集模式（保留原始深度/NPZ、同帧彩色、元数据，失败样本不删）。
- `config/depth_d435.yaml` 或新增 B 独立配置（环形参考面参数等），不动 camera.yaml / 既有 B 基线文件。
- `tests/test_depth_auto.py`（新）+ 登记 `tests/run_all.py`（该文件已有他人未提交改动，仅追加一行登记，先看 diff）。

**需用户明确授权后才改**（见下，未授权前不动）：`pipeline.py`、`integration.py`、`app.py`、`ui/*`、`config/auto_height.yaml`（Pi 版）。

## 验收条件

1. 先量化「不同位置读数不同」的来源（参考面选取 / 平面倾斜 / 边缘深度偏差 / 反光空洞 / 帧间噪声），**实测现状后与用户商量再定指标**，不预设数字。
2. 纯函数全带测试：位置修正、平面拟合、环形参考面、空洞/离群、无效→未知；`run_all.py` 全绿。
3. 位置网格实验：顶盖放画面多个位置，每处多帧，统计均值/散布/与游标卡尺真值之差；与 11-05 固定小框方案同场对照；原始深度、同帧彩色、元数据保留，失败样本不删。真机由用户配合，一次只说一个动作。
4. 保持 B 原则：显式 `cap_region`（顶盖相对绿垫的局部代表高度，非轮盘顶面）；空洞/参考不足/高残差一律未知，不用历史位置填补；高度合格 ≠ 紧固合格。
5. 深度仍须显式开启（depth.enabled=true、backend=realsense），默认彩色流程与来源 hash 不变。
6. 接主程序（若获授权）后：`--windowed` 实跑、旧模式兼容、相机线程释放；明确区分「判据/函数通过」与「主程序自动测高通过」，旧合成 4/4 / 旧单点读数不算新成绩。
7. 收尾按 AGENTS §4：现状与交接、VERSION（≤8KB）、对话存档、踩坑实录+索引，AGENTS ≤20KB；本地提交，不 push。

## 现场约束（复核项，不当永恒真理）

Pi 主机 rpi4-assembly.local（SSH 加 `-o HostKeyAlias=192.168.34.20`）；Python 用 `~/miniforge3/envs/assembly/bin/python`；D435 必须 USB3；用相机前先查 app.py 是否在跑，在跑先告知不擅自停，结束释放相机；数据放 `data/probe/` 新建日期目录再拷回；动 Pi 前先备份；不为清晰度改分辨率；不调曝光/伽马/饱和度；只用一个相机。


## 收尾记录（2026-12-03）

- 用户决定：实验期不判合格；授权改pipeline.py/integration.py/auto_height.yaml（实际未改auto_height.yaml、app.py、ui/*）。
- 改动文件：`core/depth.py`（新函数/类）、`tests/test_depth_auto.py`（新，已登记run_all，32模块全绿）、`tools/b_position_grid.py`、`tools/b_position_grid_analyze.py`、`tools/b_live_view.py`、`config/depth_auto_cap.yaml`；Pi版`pipeline.py`/`integration.py`补丁见`docs/B自动高度_源代码补丁.patch`。`calib/c5_assembly_baseline.py`、`depth_d435.yaml`未改（位置网格用独立工具）。
- 验收对照：位置网格9位置−0.64～+0.72mm（达「±1mm内」，未达0.5mm）；与11-05固定框的对照为**离线模拟**（非同场运行旧程序）；原始数据/失败样本全保留；左下一带未知；`--windowed`与旧模式兼容通过；相机线程释放通过。未验收：完整六步自动测高、可用区、位置修正启用、0.5mm。

### 补充收尾（同日后半段）
- 固定测量位置（中央偏下）验证、测完画面叠加顶盖椭圆+圆心（`pipeline.py`补丁，白色粗线）、阶梯式精度验收口径（`ACCURACY_TIERS`/`evaluate_accuracy_tiers`，已测试）均已完成并记入B验证文档；用户确认的验收口径是固定位置重复性±0.2mm、与卡尺±0.3～0.5mm，不追0.1mm。
- 评估结果：固定位置主程序14次达0.5mm档，原位6组和9位置达0.7mm档，0.1/0.3mm档未达。
- 未验收：完整六步自动测高、可用区、固定位置+0.44mm偏置修正、位置修正启用。
- 跨模块：UI红色横幅遮挡画面属F，B未改；已写`提示词_F_横幅遮挡画面.md`。1920分辨率属C，已写`提示词_C_分辨率1920与帧率.md`并由C对话评估为不可行（rev.3z.4）。
