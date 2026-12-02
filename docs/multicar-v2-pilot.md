# 多车 v2 探测与 Pilot 验收

## 当前入口 · 固定日光、城市回归与两场 Pilot

在空闲 CARLA 0.10.0 服务器执行下列命令。输入包括原始 v1 的 scene_07，以及已审阅的 `out/multicar_v2_pilot_24iylhkm` 中的矿区勘位、paint.json 和五款车的双角度车漆证据。程序核验归档哈希、地面测量和车漆原图，复用该摆位与已验证的颜色。

```bash
cd /mnt/fast18/sunbo/DINO &&
git switch codex/evidence-memory-v1 &&
git pull --ff-only origin codex/evidence-memory-v1 &&
conda activate carla10 &&
python -u run_multicar_v2_pilot.py --plan &&
python -u run_multicar_v2_pilot.py --check-server &&
python -u run_multicar_v2_pilot.py --mine-source out/multicar_v2_pilot_24iylhkm
```

1. 在 Town10HD_Opt 原机位重拍 `orbit_000/C`（1024×768）。单点通过后，在 1024×768、1536×1152 各独立重拍三张横幅和三张干净图。每档都须三张明确拒收、各标记区域残余 ≤5%，三张干净车全部通过。
2. 三关逐一从已存原图复核通过后，采城市四车 `v2_01`（1024×768）和矿区六车 `v2_09`（1536×1152，`orbit_002` 提高 2 m 并重新对准车群）。每车至少有三个实际仰角 ≥55° 的独立高空查询。换域正例沿用同一辆实体车，改变背景和车位；光照记录为固定日光。每张 ABSENT 参考来自独立供体。
3. 每个机位保存同框原始 RGB。每辆车的控制序列独立拍摄四个有车静止 burst（第四个也是紧邻移车前的基准）、两个移车空路 burst、一个还原 burst。每个 burst 控制预热 3 帧，取 5 帧的逐像素中位图。按实际帧号核对静止和移车还原间隔，容差为 3 帧。
4. 车身掩膜内以相同 3×3 平滑计算静止 P95 ≤15、空路 P95 ≤15、还原 P85 ≤15。保留逐像素确认、原始发布图的同像素差分、背景稳定性、几何、未确认比例 ≤20% 和还原 IoU ≥0.99。仅当配准与帧间隔有效、静止 P95 >15 时才允许在原机位对该车重试，最多重试两次。静止已稳时保留还原或遮挡失败。每次尝试在独立目录保存七组 RGB 中位图、目标掩膜、帧号、相机和还原位姿、确认掩膜与判定。
5. 新输出位于 `out/multicar_v2_pilot_*/`。终端最后打印 `index.html` 路径，内有城市逐题记录、横幅对照和两场 Pilot 的低空、高空、换域、缺席参考拼图。状态 `awaiting_human_review` 表示两场离线验收已通过，等待人工看图。关卡失败时查看对应 `city_*/cases.json` 和每次的 `result.json`。可用 `python -u run_multicar_v2_pilot.py --validate <本次输出目录>` 重新核验完整 Pilot。

## 历史运行记录 · 旧横幅与地图切换诊断

服务器输出 `out/multicar_v2_pilot_7_a2xzcw` 已记录横幅闸门通过。针对从 Town 切往矿区时读回 Town 的情况，可以先做空载探针，再用旧横幅接续试采。在空闲 CARLA 实例上执行以下命令。

```bash
cd /mnt/fast18/sunbo/DINO &&
git switch codex/evidence-memory-v1 &&
git pull --ff-only origin codex/evidence-memory-v1 &&
conda activate carla10 &&
python -u run_multicar_v2_pilot.py --test-switch Mine_01 &&
python -u run_multicar_v2_pilot.py --reuse-banner out/multicar_v2_pilot_7_a2xzcw
```

探针只切图，结束时恢复起始地图和世界设置。若起点已经是矿区，终端会显示 `already_active`，本次只能确认当前地图。真实切换的耗时取决于 UE 加载时间，单次切图的配置预算为 240 秒。程序等待新帧并重新读取地图名，遇到旧地图会用新的客户端连接复核。超时后对照 CarlaUnreal 终端同一时段的地图加载及 travel 日志；重新启动专用实例后，可直接重复最后一条命令。

接续会创建新输出目录，核对源运行的采集协议、六个归档样例、测光证据、图像哈希，重新计算每张的遮挡判定与标注块残余。通过后首先勘测矿区和实拍车漆，随后采六车、四车两场。来源写入 `run.json` 的 `verified_banner_source`，切换观测写入 `map_switch.jsonl`。若服务端允许直接从 Mine_01 启动，接续同样可以从矿区开始。

### 从头运行

配车与机位已确认。服务器在独占、空闲的 CARLA 0.10.0 会话执行下列命令。程序会加载 Town10HD_Opt 和 Mine_01，结束或抛出异常时恢复入口地图、天气、世界设置和观察者位置。加载地图会创建新的模拟器 episode。

```bash
cd /mnt/fast18/sunbo/DINO &&
git switch codex/evidence-memory-v1 &&
git pull --ff-only origin codex/evidence-memory-v1 &&
conda activate carla10 &&
python -u run_multicar_v2_pilot.py --check-server &&
python -u run_multicar_v2_pilot.py
```

同一条命令先执行三项检查，通过后自动采两场。每次在 `out/multicar_v2_pilot_*` 新建目录。终端打印本次路径和逐帧 clean 数。输出含逐车移车/恢复对照原图，请为大量 PNG 预留磁盘。单独查看计划可用 `python run_multicar_v2_pilot.py --plan`。

`--check-server` 只读核对客户端和服务端版本、空闲状态、演员枚举和帧号推进。如果在 `world.tick()` 抛出 `std::exception`，紧接着连 `get_actors()` 也失败，请先保存同一时段的 CarlaUnreal 终端或引擎日志，再从原启动终端重启该实验专用实例。仓库记录的启动命令如下。等地图加载好后，在另一终端执行上面的检查和采集命令。

```bash
cd /mnt/fast18/sunbo/CARLA-0.10.0/Carla-0.10.0-Linux-Shipping &&
LANG=C.UTF-8 LC_ALL=C.UTF-8 ./CarlaUnreal.sh -RenderOffScreen -nosound
```

Town 的一次测光在 ISO 12800 时中位亮度为 73。新版从 ISO 25600 开始试拍，并根据实测亮度和高光占比排除错误方向的档位。每次换档只重建 RGB 传感器，保留实例分割传感器，每组曝光仍须通过下述复拍条件。

1. Town10HD_Opt 按归档车姿重复 3 个横幅例和 3 个干净对照。程序在每种地图和天气的首个校准机位实测曝光。先以 f/1.4、1/60 秒扫描 ISO，必要时改试亮度上下限相等的 histogram 档。选中的档位须连续通过 3 次独立预热复拍，每次中位亮度在 90～140，任一 RGB 通道达到 250 的像素占比 <2%，三次的平均亮度和中位亮度各自极差 ≤3 灰阶。五款车的同一光照共用选定参数，换域换天气时重新标定。测光图、实参和逐次统计见各目录下的 `exposure_*/meter.json` 与 `sensor.json`。若 RGB 近黑或分割全空，`failed_frames` 保存两张同步原图和分项统计。
2. 移车差分每次预热 16 tick，取 5 帧中位图。原始对照噪声超限时，再对四张对照图做 3×3 均值滤波并重算噪声 P95，同时要求原像素也有移车差异。每张横幅须明确判为 rejected 且标注块残余 ≤5%，三张干净对照均须 passed。无法判定会阻止试采。
3. Mine_01 枚举出生点和去重的 OpenDRIVE 候选点。矿区标签 NONE 可以进入几何检查。实测六处车位各五个落地点、坡度、车群高差、相机走廊和逐车环绕通视；还须在两地各试摆六车，通过落稳、倾角、车距和投影留边检查。两锚点水平距离至少 65 米。可在 `v2_09_survey.json` 查看实测坐标、轮迹高程和试摆姿态。
4. 在矿区留出光照下对普通 Charger、警用 Charger、Patrol、Ford 出租车和 Mini 分别取 35°、145°。同姿态拍白、白色复拍、绿和蓝。在对齐的掩膜内确认相应色度变化超过两次白图的波动。五款在两个角度都通过绿色时整场用绿。整场改蓝同样需要五款在两个角度都通过蓝漆检验。

通过后先采当前矿区的六车 v2_09，然后回 Town10HD_Opt 采四车 v2_01（#75 与 #78）。每场 7 次下降、18 次环绕、18 个独立低角点和 8 个独立高角点。换域正例沿用原演员，重新落地、换车位和天气；六车场两个缺席 donor 各取两张不同视角的 clean 参考。独立原始 RGB 与末帧实例掩膜同步保存，差分用的中位图另存。

完成时 run.json 中的状态为 awaiting_human_review，入口是 index.html。先看每场的 reference_review.jpg，再看 high_probe 拼图和 quality.json。紫色标出原实例掩膜中未获 RGB 对照支持的部分。待人工复核的近车尾参考列在 ambiguous_ref_candidates.json。数据与问题索引在 dataset_manifest.json 和各场 queries.json。两场执行完即停。若门槛未过，进程以非零状态退出，仍请同步整个输出目录并查看拼图和错误记录。同步后可运行 `python run_multicar_v2_pilot.py --validate 本次输出目录`，离线重算门槛证据与候选/参考资产哈希。

相机配置项与测地射线对应 CARLA 0.10.0 发布源码。[RGB 传感器文档](https://github.com/carla-simulator/carla/blob/0.10.0/Docs/ref_sensors.md) · [World Python 接口](https://github.com/carla-simulator/carla/blob/0.10.0/PythonAPI/carla/src/World.cpp)

## 前次资源探测记录

本轮先确认实拍证据，再定两场 Pilot 的车型、背景和太阳角。服务器探测脚本有 plan、archive-check、inventory 和 probe 四个阶段。inventory 只查询目录；probe 在独占的空闲会话临时创建相机和车辆，移动自建演员、拍照、清理并恢复世界设置与天气。加载地图保持为 Town10HD_Opt，以复现归档横幅。探测只读取 v1 归档，输出使用全新目录。

## 服务器第一步

在已启动 CARLA 0.10.0、RPC 位于本机 2000 端口的服务器执行。同步回 Windows 时保留目录结构。每次 probe 打印独立的 out/multicar_v2_probe_* 路径，重复运行会新建目录。

```bash
cd /mnt/fast18/sunbo/DINO &&
git switch codex/evidence-memory-v1 &&
git pull --ff-only origin codex/evidence-memory-v1 &&
conda activate carla10 &&
python -u capture_multicar_v2.py --stage probe
```

只看服务器提供的地图、蓝图 ID 和当前地图出生点数时，可单独执行 `python -u capture_multicar_v2.py --stage inventory`。离线验 v1 的六组原图与掩膜可执行 `python capture_multicar_v2.py --stage archive-check`。离线查看两场安排可执行 `python capture_multicar_v2.py --stage plan`。

请同步本次的**整个探测目录**。先看 `report.md`、蓝图对照图、`variant_review.json`、`banner/comparison.jpg` 和 `banner.json`。报告里每项保留资源名、原图或渲染限制。相机/会话出错时还会有 `cleanup.json`、错误文本或同步重试记录。尚未调用渲染前出现的版本、归档、地图或会话错误需先解决。枚举到的地图只说明已安装；下一步核验候选点的相机净空、车距和环绕覆盖。

## 漆色、持久外观和遮挡

- 对带可写 color 的蓝图在相同地点、车姿、天气用两个视角拍白、独立重生的白、红、蓝。只在经移车校准的实例掩膜重合区测色，比较预期色度变化，并用白对白估计重生、光照变化的干扰。两种改色两角都通过才列入 RGB 配色候选。这是三种测试色的渲染证据，Pilot 仍需验收最终选定的绿、象牙色等实际颜色。无 color 属性的蓝图只允许登记经实拍确认的原厂固定外观。
- 同家族异变体进入同视角的并排拼图。对蓝图公开的涂装、贴纸、牌照、配件等可写属性，若有枚举值则实拍一个替代值。只在变更可复现、组件在评测分辨率可见，且跨背景、换车位后仍存在时，才承认同款同色的个体线索。未暴露或未验证的组件列为未知。若只有普通版和警用版可辨，则标记为变体级，真实的个体级泛化仍待验证。随机 actor ID 和车位不参与造身份。
- 横幅回归从 v1 的已验收 scene_07 恢复四辆车的冻结位置及两个传感器机位。逐例仅移走待验车辆，保留邻车。每例记录原状、空位、空位复拍、恢复原状、原始掩膜和有 RGB 变化证据的子掩膜。背景漂移、恢复不对齐或重复噪声过大使该例不能认证；差异不足也可能源自车漆与背景近色，保守记为证据不足。
- 三个阳性为 orbit_008/A、probe_007/B、probe_008/A，配对阴性为 orbit_000/A、B、C。每张阳性另有一小块从 RGB 人工选出的横幅内部区域，在归档实例掩膜内。通过要求既包括整图降级，也包括该块至少 95% 像素被排除。对照需通过且保有足够的真实前景。所有阈值在配置中预先给定。6 例通过仍需在新场景拼图复核，尤其检查风吹布料、阴影和颜色接近的车。
- Pilot 的所有写入和查询沿用同机位空场及复拍检查；clean 的两种编码器都使用经确认的子掩膜，存下 raw、confirmed、ignore 以及降级原因，便于复查。发现疑似遮挡且不能认证，整条观测退出 clean。探测报告生成并人工确认前，Pilot 不启动。

## v2 的配置草案

配置为 12 场，其中 9 场四车、3 场六车，7 个训练背景、5 个验证背景。两场 Pilot 为 v2_01（四车、阴天、象牙色为主）和 v2_09（六车、留出光照、绿色为主）。场景间轮换车漆，可视觉核实的同家族变体和同色不同车身需同时出现；不要求每辆车都能重新喷漆。颜色分配、可用地图、实际蓝图和开阔锚点均待探测报告确认。预留至少一个只出现在验证集的车型家族，独立参考图的地点、车辆身份及相关派生图与其所在划分绑定。

每场拟保留 7 帧 descent、18 帧 orbit、半步错开的 18 帧 low_probe，及相对高度 19–22 米、水平偏移约 5 米的 8 帧 high_probe。按每辆车实际车身仰角和每帧能见度索引高角题；仅写 orbit 的跨高度实验整段排除 descent，所有 probe 都禁写。不同轨的相机中心与原始图片均需独立。换域正例使用同一实际演员，在相距至少 65 米的其他背景调换车位、改变朝向/光照再拍。留存 actor 生存期、持久实例键、蓝图、漆色和组件状态。每个验证场计划至少 4 个独立无目标参考，用同色异型或同家族异变体 donor，确认 donor 未进入搜索场的候选集合。对不可见个体差异的负例单列人工复核。

## 题目与缓存契约

每份 reference 有 reference_instance_uid、场景候选实例列表、presence_truth、identifiability、图片/确认掩膜哈希、来源场景与 split。参考歧义由人工按模型实际分辨率记录 plausible_answers 和 review_reason。标签仅评测侧可见。

| 回答 | 统计方式 |
|---|---|
| 候选车辆 | 可辨正例记身份正确或错认，无目标题记误接收。 |
| ABSENT | 可辨无目标题记正确拒识，可辨有目标题记错拒。 |
| INSUFFICIENT | 可辨题的暂缓决定或预算截止时弃权，参考本身歧义的题记合理弃权。主动模式预算尚有剩余时继续观察。 |

歧义题的强行判定单独统计。每步报告全部题数、作出身份或 ABSENT 决定的比例、已决定题中的错误比例、三类题各自的弃权率。规划器在线停机只用当时可得信息；首次稳定答对是单列的离线诊断。待审样本暂不计分。OSNet 与 DINOv2 的缓存键共同包含图像、确认掩膜、预处理和编码器版本摘要；参考图、未来帧、仿真身份与真值方向均与预测组输入隔离。每车八槽按实际字节做容量对照。读出依次比较现有最大余弦/最近槽、三维加权插值、只学槽权重、完整特征预测。

## 两次人工确认

1. 查探测表与横幅回归，确定可用车型、可分辨难对和 Pilot 地图/车位，锁定两场清单。
2. 仅采两场，交付候选/参考实例与无目标对照、四段轨迹与换域原图、遮挡对照拼图以及按车/轨迹的质量和覆盖报告。再次停下，人工检查后决定是否放开全量。

## 矿区六车的离线复核

首辆车的有车对照使用本站的初始中位图。后续每辆车使用上一辆移回原位后的中位图。上一辆的恢复检查失败时，回退到本站初始中位图。每车记录实际使用的对照文件和哈希，验收按实拍帧号重建顺序。确认前景还要求发布的原始 RGB 在同一像素上与两张空路图都有差异。

在服务器读取旧 Pilot 的全部归档 PNG，复算可见性、确认面积及每车分阶段的数量与角度覆盖，可以执行

```bash
cd /mnt/fast18/sunbo/DINO &&
git switch codex/evidence-memory-v1 &&
git pull --ff-only origin codex/evidence-memory-v1 &&
conda activate carla10 &&
python -u audit_multicar_v2_clean.py out/multicar_v2_pilot_24iylhkm --replay-adjacent
```

输出位于同级新目录 `multicar_v2_adjacent_*`。`replay.json` 包含逐帧噪声、确认面积、变为可用和失去资格的帧号，以及各车的覆盖判定。`low_fill.jpg` 在存在低填充率观测时展示这些车的带背景裁图。该命令仅使用服务器磁盘与 CPU，可在 CARLA 关闭时运行。旧批次缺少 ABSENT 阶段，整场回放只评估已拍阶段。

### 六车机位小样

从原六车 Pilot 目录读取勘位、车漆、车队与天气。在同一矿区摆位以 1024×768 和 1536×1152 两种原生分辨率拍摄，第二组沿用第一组的曝光锁。每组包括六个原机位、`orbit_002` 原地抬高两米并重新对准车群的一帧，以及 `high_probe_001` 原位独立复拍的一帧。两次高空观测只用于检查重复性。两组各八次，输出独立于正式场景。

```bash
cd /mnt/fast18/sunbo/DINO &&
git switch codex/evidence-memory-v1 &&
git pull --ff-only origin codex/evidence-memory-v1 &&
conda activate carla10 &&
python -u run_multicar_v2_mine_camera_check.py out/multicar_v2_pilot_24iylhkm --capture
```

程序在专用空闲 CARLA 会话上运行，采完后恢复地图和世界设置。`out/multicar_v2_mine_camera_check_*/report.md` 按车对比两档的确认像素、填充率、噪声与最终质量，标出摆位或相机不一致的配对。`comparison.jpg` 提供对应原图裁剪。每档的 `frames.jsonl` 及掩膜都保存在各自子目录。四车场、跨域和 ABSENT 不在此次机位诊断范围内。

### 矿区有车复拍噪声对照

以六车机位实拍归档为输入，沿用归档摆位、1536×1152 和矿区手动曝光锁。下面第二次调用在服务器实拍，结束时停在诊断报告。

```bash
cd /mnt/fast18/sunbo/DINO &&
git switch codex/evidence-memory-v1 &&
git pull --ff-only origin codex/evidence-memory-v1 &&
conda activate carla10 &&
python -u run_multicar_v2_noise_check.py out/multicar_v2_mine_camera_check_mn0a5pbi &&
python -u run_multicar_v2_noise_check.py out/multicar_v2_mine_camera_check_mn0a5pbi --capture
```

矿区按当前地图读回的风速和显式零风、同机位控制预热 16 帧和 3 帧组成对照。若地图默认风速已经为零，只比较两种时序。到达新机位的预热和每次五帧取中位数保持一致。每站先收集全车静止的短间隔和等间隔对照，再按正式流程逐车移走、拍两次空路、还原。各组 `pairs.json` 保存每辆车的四个 P95、两段实际帧差、位姿配对和正式质检结果。静止段先于移车段，组间依次采集，风速变化的结果可用于选择设置，云反光的归因仍需额外证据。

城市用原分辨率和原控制间隔、候选分辨率和短间隔零风各重拍横幅 3+3，按原掩膜与对应比例的同一区域检查残余 ≤5%。矿区零风短间隔组重复七个难机位，并补齐八个独立高角机位。报告单列各车在仰角 ≥55° 的合格机位数。相同位置的重复观测只计一次。退出码 2 表示实拍结束、诊断条件仍有未通过项。优先查看新目录 `out/multicar_v2_noise_check_*/report.md`、两组 `banner.json` 和各组 `pairs.json`。

### 晴空与原云量的独立诊断

`4x88wc2e` 的城市 1024 组只归档了云量 10，未记录风速。1536 组显式零风，测光中止。下一轮分两地记录，先测矿区，再测城市。每个阶段独立检查空闲状态、切图、保存结果并恢复世界。

```bash
cd /mnt/fast18/sunbo/DINO &&
git switch codex/evidence-memory-v1 &&
git pull --ff-only origin codex/evidence-memory-v1 &&
conda activate carla10 &&
python -u run_multicar_v2_cloud_check.py out/multicar_v2_mine_camera_check_mn0a5pbi --stage both &&
python -u run_multicar_v2_cloud_check.py out/multicar_v2_mine_camera_check_mn0a5pbi --stage both --capture
```

单独补测时用 `--stage mine` 或 `--stage city` 替换最后一行的 `--stage both`。每次运行创建独立的 `out/multicar_v2_cloud_check_*`。单阶段报告只判该地。

- 矿区复用原始六车摆位和 ISO 38400 曝光锁。在相同的零风、太阳高度 32° / 方位 305°、机位、分辨率和控制间隔下比较云量 52 与 0，同时比较控制预热 16 帧与 3 帧。默认风速非零时另拍原云量的两组默认风速。两个零风短间隔组都实拍八个高角机位，按车统计 clean 且仰角 ≥55° 的不同位置。晴空另用太阳高度 65° / 方位 42° 拍七个难机位，单列太阳角影响。
- 城市在 1024 和 1536 两种原生分辨率下各做云量 10 与 0 的完整 3+3，均显式设零风，太阳高度 60° / 方位 30°。固定手动 ISO 19200，安装传感器后首个测光样本预热 96 帧，再按原间隔取后两张。测光保持亮度中位数 90–140、过曝比例 <2%、三张亮度均值与中位数各自极差 ≤3。某组测光失败时保存原因，其他组可独立继续。
- `report.md` 按组列出同一机位同一辆车的静止和还原 P95、超 15 次数、配对变化、clean 数和前景过曝比例；城市逐图列出回归状态和横幅标记块残余。逐车明细在矿区各组的 `pairs.json`，城市原始记录在各组的 `banner.json` 或 `banner/exposure_01/meter.json`。退出码 2 表示有测量缺失或所选阶段未通过。诊断结束停在报告，Pilot 和全量采集另行放行。
