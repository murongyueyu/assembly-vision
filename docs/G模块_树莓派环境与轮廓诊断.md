# G：树莓派环境、按需深度与电脑预览（2026-10-22）

本轮仅G部署，用户另外明确授权pipeline采集调度及Pi功能联调时序覆盖。当前不是树莓派完整装配验收：静态四件已识别、D放行并开工，取件仍0/4；物理显示器黑屏，按用户要求将实际桌面转发到电脑。后续现场结果追加，不覆盖原失败。

## 环境与版本

- 树莓派：pi@192.168.182.78，rpi4-assembly，Debian13.7/aarch64。
- 使用/home/pi/miniforge3/envs/assembly/bin/python：Python3.12.15、OpenCV4.14.0（Qt5）、numpy2.2.6、pyrealsense2 2.59.1。系统Python3.13缺cv2/SDK，但项目环境完整，无需据此重装。
- SDK识别D435，SN262322070302，固件5.17.3.10，USB3.2，640×480@30；控件13项写入成功，曝光实际126。只记录实际回读，不把Windows曝光156档位假定为Pi值。
- 原远端仍±3mm，已同步本地09110c1的68.5mm高度上限实现；原app/integration另有平台换行适配，已备份，不把远端视为干净Git检出。所有本轮覆盖文件先存data/probe/g_before_20261022和g_before_functional_20261022。
- A模型/policy、B源、相机、workpiece、calibration已逐项hash核对；segment和part_identity归一化换行后与Windows一致。冻结sequence文本按原字节复制，未放松hash检查。

## 原失败与最小改动

原配置连续12次静置观测约1.2～2.4秒才发布，超过1秒有效期，UI清除轮廓；单帧A四类分数均1.0。Pi原环境30模块回归通过，因此不能把画面无轮廓归因于缺包或缺模型。

pipeline原_c_acq_loop每次都read(want_full=True)，持续进行深度对齐与整图XYZ计算。现仅在i请求时由唯一采集线程读取新的同帧彩色/深度/点云；正常A/C/D/E只用彩色。测量帧与ROI底图同源，跨复位、缺深度、超时仍拒绝；不在UI线程再次读相机，不拼接旧深度。

按原时序改后，真实窗口轮廓恢复，但处理约0.7～1.05秒仍不能满足D/E的0.5秒连续间隔，A原确认间隔甚至只有0.25秒。线程数1/2/4的旧图处理约0.64秒，改变线程数没有解决问题。性能剖析中C.observe约0.458秒/次、masked_correlation约0.341秒/次，是后续优化证据；本轮没有重写它们。设备读数无降频告警、约54.5℃；不能以一次读数声称长期性能达标。

## 用户新授权的功能联调入口

用户明确要求暂不保留时间限制、先完整跑通。另存config/abcde_integration_pi_functional_candidate.yaml：max_age_s、D/E max_gap_s、A连续确认gap均3秒。仅通过pipeline对内存副本生效，旧候选不变；仍要求7帧、身份分数0.85、原尺寸/几何和同帧证据。UI明确显示Pi功能联调。完全遮挡且未观测离槽不补记，四步也不代表整机质量通过。

树莓派桌面启动：

```bash
cd ~/assembly_vision
bash deploy/pi/run_abcde.sh
```

脚本固定正确环境、显式Pi候选和960×540窗口。原run_app.sh不带集成参数时仍可能走旧兼容流程，不能拿它验收本轮。

## 电脑显示

Pi桌面为labwc/Wayland，HDMI-A-1为1024×600。远端grim截图能看到桌面与程序；用户反馈实体屏幕黑屏，wlopm检查为on且已尝试唤醒，实体黑屏原因未确认。另发现OpenCV窗口初始仅约400×300，已对当前窗口放大。

deploy/pi/desktop_preview.py复用Pi现有grim和Python标准库，每秒输出一次PNG，服务仅绑定127.0.0.1:18478；经SSH转发到Windows同一端口。树莓派grim编译禁用JPEG，实际使用PNG，不能仅凭-h列出jpeg就判支持。电脑HTTP已实际收到PNG；浏览器已打开http://127.0.0.1:18478/。页面仅查看，不转发键鼠，也不是PC代替Pi计算。

重连时需要先在Pi启动预览服务，再从电脑建立SSH转发；这是SSH服务，使用pi账号登录凭据，Wi-Fi密码不等于账号密码。登录密码和私钥不进入Git。

```bash
# Pi桌面用户环境；现有会话已启动，不要重复启动占端口。
cd ~/assembly_vision
python=~/miniforge3/envs/assembly/bin/python
"$python" deploy/pi/desktop_preview.py
```

```powershell
# 另开电脑终端建立隧道，保持该终端运行。
ssh -N -L 127.0.0.1:18478:127.0.0.1:18478 pi@192.168.182.78
```

## 验证与证据边界

- Windows新增按需采集回归通过：正常不取深度，一次请求对应新帧；缺深度、跨复位拒绝；Pi候选仅覆盖时间参数，旧配置保持原值。最终30模块通过，旧合成4/4、旧及集成窗口通过。
- Pi调度改动后的30模块回归通过；功能候选追加后的全量最终回归另记，不能沿用上次结果。
- Pi真实--windowed启动/显示截图/退出通过；硬件按需请求得到同帧480×640彩色与480×640×3 XYZ、正确设备内参。该请求仅验证采集调度，未人工选顶盖、不是高度合格验收。
- Pi功能候选实际四件确认、D ready及流程开工通过，取件0/4、事件0。暂停取件排查显示；完整四步与高度待现场继续，实时门槛未验收。
- 本机初始失败证据：assembly_vision/data/probe/g_static_20261022_01；当前桌面截图g_desktop_20261022.png、电脑HTTP图g_pc_preview_resized.png。
- Pi证据目录均在~/assembly_vision/data/probe：g_static_20261022_01、g_static_20261022_threads1、g_profile_threads_*.txt、g_post_window_20261022_retry、g_post_window_20261022_threads1、g_depth_request_20261022、g_functional_live_20261022。最后一个窗口仍在运行，observations.jsonl/progress.json持续写盘，不为导出日志关闭窗口。连续观测不计作独立试验。

后续先确认电脑画面可用，再每次只提示一个真实动作并核对事件。不可把联调3秒通过写成原1秒/0.5秒通过；不得把高度或紧固性填为假通过。


## 用户暂停（2026-10-22）

用户已确认电脑浏览器能正常看到Pi画面，随后明确要求暂停工作并关闭树莓派。停止进一步开发和现场取件；最新状态为D开工通过、取件0/4，完整四步/高度未验证。已请求远端写暂停检查点、正常停止证据程序后关机。当前代码/文档尚未完成收尾提交；恢复时先核对工作区、Pi电源/IP、SSH隧道和任务卡，不能沿用旧现场开工状态。


## 重连与电脑显示恢复（2026-10-22）

用户修好屏幕后要求重连及电脑远程显示。本次仅恢复SSH和桌面预览：旧IP78超时，rpi4-assembly.local解析至192.168.182.20；使用原主机密钥严格核验成功。Pi预览服务PID1924，Windows本地18478隧道连通，实际收到桌面PNG并打开浏览器。当前桌面正常，未重启识别程序或沿用旧开工状态；此前开发/现场验收仍待继续。预览仅查看，每秒刷新，无键鼠控制。


## 按用户要求重启识别（2026-10-22）

已通过deploy/pi/run_abcde.sh启动Pi功能联调候选，远端PID2050；放大当前窗口并从电脑实时预览取得桌面截图g_restart_recognition_desktop.png。截图四类轮廓可见，显示D开工通过、取件0/4；本次未重新确认实物摆放或执行取件，不视为新增现场验收。SSH/桌面预览保持运行，未重跑标定、修改算法或启动其他模块开发。


## 实体屏黑屏与再次重启（2026-10-22）

用户反馈启动识别后实体屏黑屏。故障时远程桌面仍有正常图像，HDMI-A-1 on/1024×600，throttled=0x0、约63.7℃；识别PID2050约188%CPU，不能单凭这些判断算力不足。内核出现vc4-drm gpu: swiotlb buffer is full（请求897024 bytes、total32768 slots、used560 slots），同时USB2IIC_CTP_CONTROL在usb1-1.4每约4秒断开重连。暂挂全部识别线程后，用户仍报告实体屏黑屏；不能称为单纯CPU负载已定位。

用户随后自行重启并确认恢复。已重新连接，预览服务PID1949、SSH隧道及PNG接收恢复；识别未自动重启。新启动约78秒时尚未看到同类GPU告警/触控USB断开。上一启动无持久journal，不能补称已保存完整旧内核日志，关键信息保留在本记录及工具会话。电脑图像见data/probe/g_black_display_running.png与g_after_display_reboot.png。当前仅重启恢复，根因及长期稳定性未确认；后续宜比较无相机窗口、无窗口采集与完整窗口，分别核对物理屏和系统日志，不能直接更换内核参数或把扩大DMA缓冲当已证实方案。


## 无窗口对照与屏幕供电确认（2026-10-22）

用户确认空载桌面正常后，进行了约20秒无窗口识别，按用户要求重试第二次约30秒。第二次用户明确确认「又黑屏或无信号」；因此本轮故障可在不创建识别窗口时复现。两次程序正常结束，第二次确认识别进程已退出；内核无新的swiotlb告警，但屏幕USB2IIC_CTP_CONTROL仍约4秒断开重连，throttled=0x0。这不支持只改窗口大小或直接认定CPU算力不足。

用户已确认屏幕从树莓派USB取电。当前优先假设为屏幕/相机共用USB供电引起外围设备异常，仍待验证，不能写成已定位。官方Pi4总USB外设额度1.2A，参考https://www.raspberrypi.com/documentation/computers/raspberry-pi.html#power-supply 。已要求下一步仅将屏幕供电移至符合屏幕标注的独立5VUSB电源，HDMI保持，待用户确认后才做同条件复测。当前识别停止，电脑预览继续。

远端证据：data/probe/g_headless_display_compare.log、g_headless_display_compare_02.log、g_headless_after_kernel.log、g_headless_02_kernel.log、g_headless_02_result.json；第一次-before文件是否完整未审计，不作依据。本轮是显示故障诊断，不是装配或高度验收。


## 独立屏幕供电对照通过（2026-10-22）

用户将屏幕改为独立5V供电、保留HDMI后确认桌面正常。同条件无窗口复测exit0、33.7368秒，无新增触控USB掉线或swiotlb告警；用户确认正常。随后启动相同Pi联调候选带窗口、放大窗口并保持电脑预览，用户两次确认「可以正常显示」「持续正常，未再黑屏」。识别进程PID3156保持运行。

这是独立供电条件下的受控显示复验通过，支持共享USB供电/连接条件与故障有关；移走屏幕USB也改变触控数据链路，尚不能区分电源与触控链路具体根因，不宣称长期稳定性或CPU性能验收。保持屏幕独立供电，避免直接恢复原共用供电。

远端证据data/probe/g_independent_power_headless_20261022和g_independent_power_window_20261022含app日志、前后kernel和result.json；本机图像g_independent_power_window.png。后续继续四步前需新确认摆放并建立完整证据会话，不把显示通过当装配/高度通过。
