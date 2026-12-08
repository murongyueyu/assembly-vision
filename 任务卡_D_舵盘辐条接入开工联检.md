# 任务卡 D：舵盘辐条完整性接入开工联检

> 日期 2026-12-08。**本任务卡只做 D 模块**（AGENTS §0：合格性 / 齐套性判据，含开工联检）。
> 来源：老师四项优化之①——舵盘 8 根辐条可拆，缺辐条要触发「零件不完整」。
> 前置：A 已交付判据（提交 c1b7a3a、验证 8a3a5b8），本卡只负责把它**接进开工联检**。
> A 的交付与接线说明：[ai_测试工具/A舵盘辐条/README.md](ai_测试工具/A舵盘辐条/README.md)。

## 1. 目标与口径（用户 2026-12-08 定）

- **只在开工前检查一次**：D 开工联检放行前，轮盘必须被确认「辐条完整」；装配中途（E 已开始取件后）**不再检查**。
- 检查时手已离开料盘、画面静止。手 / 手套还在 → 不判、等待，不能当成通过。
- 结论三种，处理不同：

| 辐条确认结果 | 轮盘槽 | 整体 | 允许开始 |
|---|---|---|---|
| 完整（8/8，多帧确认） | 匹配 | 照原逻辑 | 照原逻辑 |
| 缺 N 根（多帧确认） | **零件不完整**（报警，附方位） | 报警 | **否** |
| 未知 / 尚未确认 | 不确定（原因写「辐条检查中」或具体原因） | 等待 | **否** |

- **未知 ≠ 合格**：没确认完整就不放行。不允许为了放行把未知当完整。
- 方位号跟画面走（正上方起顺时针 1～8），分界线附近可能差一位，报警文案用「约 N 号方位」。

## 2. A 已交付的东西（只读，不改）

| 项 | 位置 | 说明 |
|---|---|---|
| 单帧判据 | `assemvision/core/spoke_check.py` 的 `check_spokes(bgr, seed_center, p)` | 输入正式 640×480 BGR（scale=1）＋轮盘圆心种子（像素，偏 ≤8px 可用） |
| 多帧投票 | 同文件 `SpokeVoter(confirm_frames, max_unknown_gap, vote_angle_tol_deg)` | `update(r)` 返回已确认结果或 None；未知帧不投票 |
| 参数 | `config/spoke_check.yaml` ＋ workpiece 的 `segment.glove`，用 `load_params(spoke_cfg, wp_cfg)` 合成 | **不在 workpiece.yaml**：D 冻结了它的 sha256 |
| 结果字段 | `status`（完整 / 缺辐条 / 未知）、`missing`、`unknown`、`reason`、`summary()` | `summary()` 可直接作文案 |
| 实测 | 开发集 37 张全符合；验证集 86 张 84 对、2 未知、0 误判 | 树莓派 55ms/帧（有手套 101ms） |

A 判据的阈值、环带、找圆参数**都不归本卡改**。接线中发现判据本身的问题，记下来交回 A，不在 D 里绕过或改阈值。

## 3. 开工必做（先核对，再动手）

1. **以树莓派代码为准。** 2026-12-08 核对：`core/checks.py` 两边一致；树莓派的 `pipeline.py`（差约 750 行）、`integration.py`（约 430 行）、`app.py`（约 110 行）都比本机新，界面还多了 `ui/workflow.py`、`ui/operator_view.py`。**在树莓派代码上设计和修改**，本机不是基线。
2. 树莓派正式入口：`bash deploy/pi/run_ui6.sh` → `config/abcde_integration_pi_ui6_candidate.yaml` → 工序文件 `process_sequence_size_candidate.yaml`（被 `sequence_sha256` 锁定）→ D 配置 `prestart_check_size_candidate.yaml`（按文件名引用）。动任何文件前，先 `grep sha256 config/*.yaml`，确认它没被别的配置锁 hash（实录 2.80）。
3. 树莓派 `workpiece.yaml` 的冻结 hash 是 `1970fc11…`（与本机 `12bdba31…` 不同，多了双手套 `max_gloves`）。**两边都不许改 workpiece.yaml。**
4. 树莓派上还没有 `spoke_check.py` / `spoke_check.yaml`，需要从本机提交 c1b7a3a 拷过去（只拷这两个文件，不覆盖别的）。
5. 改树莓派文件前一律留 `.bak_20261208_spoke` 备份（项目惯例），并导出补丁到本机 `docs/`。

## 4. 建议的接法（D 自己定，但不能违背 §1）

**判据层（`core/checks.py`，纯函数、可测）**

- 新增纯函数，例如 `apply_spoke_to_prestart(result, spoke)`：输入 `evaluate_prestart` 的单帧结果和「当前已确认的辐条结论（或 None）」，只改 `slot_wheel` 这一槽：
  - 轮盘槽本来不是「匹配」→ 原样返回，不跑辐条；
  - 匹配 + 已确认完整 → 不变；
  - 匹配 + 已确认缺辐条 → 该槽改为报警状态（建议新状态名如 `incomplete`，原因「零件不完整：缺 N 根（约 X 号方位）」）；
  - 匹配 + 未确认 / 未知 → 该槽改为 `unknown`，原因「辐条检查中」或具体未知原因。
- `_prestart_summary` 要把新报警状态算进 `alarm`（现在只认 `missing` / `wrong`）；`PrestartGate` 里对报警的 `alarm_frames` 确认逻辑也要覆盖新状态。新状态名改动面大的话，也可以复用 `wrong`，但原因文字必须写清是辐条不完整，不能和「错件」混淆。

**编排层（树莓派 `pipeline.py` 的 `_d_process_once`）**

- 在 `evaluate_prestart(...)` 之后、`self.d_gate.update(...)` 之前接入。
- **只在这些条件都满足时**才调用 `check_spokes`：轮盘槽单帧结果是「匹配」（`evaluate_prestart` 已经在 `observation.slots['slot_wheel']['glove_fraction']` 超过 `association.max_glove_fraction` 时判不确定，匹配即说明手套没压在槽上）；E 还没开始（`self.sequence.started` 为假）；本轮还没确认结论。
- 种子圆心：用轮盘槽匹配物体（`result.slots['slot_wheel'].object_index` 对应的 `objects[i].contour`）的质心。
- 图像用同一帧的 `frame.left`（已保证 640×480、scale=1）。
- `SpokeVoter` 挂在 pipeline 实例上；**复位时机**：轮盘槽不再匹配（轮盘被拿走或换了）、按 R 复位 / E generation 变化、程序重启。已确认结论在复位前一直沿用，不再每帧重跑（省时间）。
- 耗时：每次约 55ms。只在未确认时跑、确认后停，必要时再隔帧调用（例如每 3～8 个 D 帧一次）。实测 D 帧率掉多少要报出来。

**配置**

- 开关与参数文件路径放在 D 自己的配置里（建议 `prestart_check_size_candidate.yaml` 加一段 `spoke:`，含 `enabled`、`config: spoke_check.yaml`、调用间隔），**默认关**；关闭时行为必须与现在逐字段一致。
- 先查 D 加载配置时有没有「键集合必须完全相等」的严格校验（树莓派 `pipeline.py` 第 114 行附近就有这种写法），有就同步更新校验和测试。
- `confirm_frames` 现为 5（A 的初值），按实际调用频率重定：目标是从手离开到确认大约 1～2 秒。

## 5. 不属于本卡、不要顺手做

- **界面显示**（F）：树莓派 `operator_view.py` 目前**不显示 D 逐槽原因**，所以本卡做完后，缺辐条时操作员只看到「不能开始」，看不到缺几号方位。要显示「辐条：完整 / 缺 N 根（约 X 号方位）/ 检查中」，另开 F 任务。D 只保证原因文字放进结果里。
- 改 A 的判据、阈值、`spoke_check.yaml` 的数值；改分割色域、v5 模型、`part_id` 门槛。
- 改 `workpiece.yaml`、`camera.yaml`、C 观察器、B 深度、E 的工序推进。
- 装配中途检查辐条。
- 如果用户要求在本对话一起做 F 的显示，按 AGENTS §0.2 先连续 3 次提醒确认。

## 6. 测试

- 新增或扩展 `tests/test_prestart_check.py`（或新建 `tests/test_prestart_spoke.py`，登记进 `run_all.py` 的 `MODULES`），覆盖：
  - 轮盘匹配＋已确认完整 → 照常可放行；
  - 匹配＋已确认缺 1 根 / 缺 2 根 → 报警、不放行、原因含方位；
  - 匹配＋未确认 / 未知 → 等待、不放行；
  - 轮盘不匹配（缺件、错件）→ 辐条不参与，原结论不变；
  - 开关关闭 → 与现行为逐字段一致；
  - 复位：轮盘离槽后投票清零；
  - E 已开始 → 不再调用辐条检查（可用计数桩验证）。
- 可复用 A 的真机固定样本 `tests/data/spoke_d435/`（128×128 裁图）做一条端到端用例。
- 跑完整 `run_all.py`（当前本机 33 模块）全绿；在树莓派上同样跑一遍。

## 7. 真机验收（树莓派、正式工位、ui6 入口）

每项至少 3 次，如实报次数，不写成准确率：

1. 四件齐、轮盘完整、手离开 → 能放行，记录从手离开到放行的时间。
2. 轮盘缺 1 根、缺 2 根（换不同位置）→ 不放行、报零件不完整，方位与实物一致（看调试日志或 `ASSEMBLY_DEBUG_JSONL`）。
3. 戴手套的手停在轮盘上 → 等待、不放行、不报缺；手拿开后正常出结论。
4. 放行后开始装配、取走轮盘 → 不再出现辐条报警。
5. 按 R 复位后换一个缺辐条的轮盘 → 重新检查并报警。
6. 报 D 帧率与开关关闭时的对比。

## 8. 收尾（AGENTS §4）

更新 `docs/现状与交接.md`（老师四项第①条进度），`VERSION.md` 加一行，追加对话存档，新坑写进 `docs/踩坑实录.md` 并加索引；树莓派补丁导出到本机 `docs/`。提交前确认 AGENTS ≤ 20KB、VERSION ≤ 8KB。只做本地提交，不 push。

## 9. 回退

开关默认关；关闭即恢复原行为。完全回退：还原树莓派 `.bak_20261208_spoke` 备份，删掉拷过去的 `spoke_check.py` / `spoke_check.yaml`，从 `MODULES` 去掉新测试。`workpiece.yaml`、`camera.yaml`、v5 模型、工序文件的 hash 都不变。
