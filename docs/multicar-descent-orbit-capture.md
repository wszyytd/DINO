# CARLA 多车下降与环绕采集

入口 `capture_multicar_descent_orbit.py` 使用 `configs/multicar_descent_orbit_v1.json`。每个背景只收一个通过验收的场景。默认每场 4 辆，6 个训练背景、2 个验证背景，共 344 个源 RGB 帧。pilot 为 1 个训练背景、1 个验证背景，共 86 帧。两次运行用不同目录；pilot 用于调采集参数，正式划分以全量 manifest 为准。

## 在服务器运行

在独占、空闲的 CARLA 0.10.0 会话使用 `Town10HD_Opt`。先做 pilot：

```bash
cd /mnt/fast18/sunbo/DINO
git switch codex/evidence-memory-v1
git pull --ff-only origin codex/evidence-memory-v1
conda activate carla10

python capture_multicar_descent_orbit.py --stage dry-run
python capture_multicar_descent_orbit.py --stage dry-run --pilot
python capture_multicar_descent_orbit.py --stage preflight --pilot && \
python -u capture_multicar_descent_orbit.py --stage capture --pilot && \
python capture_multicar_descent_orbit.py --stage validate --pilot && \
python capture_multicar_descent_orbit.py --stage preview --pilot
```

将 `data/multicar_descent_orbit_v1_pilot` 整个目录同步到看图机器，直接打开 `preview/index.html`。选择场景，播放下降和主环绕；点“查看独立查询”切到半步偏移的机位。滑块可逐帧检查原图、彩色掩膜、逐车裁剪、可见像素、填充率与车身方位。重点看高空首帧是否四车齐全、近端是否太贴、远端车身是否太小、车顶或车尾是否被树遮住，以及同色车在不同方向上还看得到哪些外观特征。

**人工复核 pilot 后再运行全量采集：**

```bash
cd /mnt/fast18/sunbo/DINO
conda activate carla10
python capture_multicar_descent_orbit.py --stage preflight && \
python -u capture_multicar_descent_orbit.py --stage capture && \
python capture_multicar_descent_orbit.py --stage validate && \
python capture_multicar_descent_orbit.py --stage preview
```

默认数据目录为 `data/multicar_descent_orbit_v1`。自定义目录用 `--output <目录>`，后续阶段指向同一目录。切换三车或更改阈值时复制配置，设置 `vehicle_count: 3`，对 dry-run、preflight、capture 传同一个 `--config`；使用新的输出目录。validate 和 preview 读取数据集内冻结的配置。

## 车辆与背景

默认组合在浅白、石墨灰、银灰间轮换。普通 Charger 与警车或同蓝图近灰阶组成困难对，另有至少一对同色异型车。三车取配置的前三项，仍保留两类比较。实际 A/B/C/D 标签逐尝试打乱，车辆独立在全圆采样 yaw。保存请求车漆和实际 actor 属性，警用涂装的实际效果在预览中复核。

只读 preflight 检查客户端与服务器版本、地图、异步空闲状态、所有五个蓝图及颜色属性、平缓出生点和静态包围盒。根据静态障碍净空和点间距离选点；不同背景的主点及备用点均至少相隔 60 m，同一背景的重试保持原 split。三车用三角形，四车用方形，布局整体旋转并分别扰动。落地制动后检查速度与连续位姿，再冻结车辆。默认倾角上限 9°、相对请求高度偏移上限 1.1 m，包围车身水平投影的圆盘之间净距至少 0.65 m。

以实际车群中心为注视点，先拍 7 帧下降（22 至 9.2 m），再拍高度 8.5 m 的 18 个环绕机位，步距 20°。半径从 13.5 m 与车群外接半径的 1.8 倍中取大者，以 0.25 m 递增，直到所有机位都能给所有车辆的 3D 框留出 4.5% 画幅边缘，最多 21 m。probe 拍 18 张新 RGB，方位偏移 10°，高度增加 0.8 m、半径增加 0.6 m。调整 `path.steps` 可以改为 24 个环绕和 24 个 probe。每车方位用实测相机位置、车辆 3D 中心及车身 yaw 计算：

```python
azimuth = (math.degrees(math.atan2(cam_y-car_y, cam_x-car_x)) - car_yaw + 180) % 360 - 180
```

静态建筑、墙和可用的杆、交通灯语义框按世界位姿检查相机相邻机位之间的线段及闭环，按相机净空和圆弧弓高扩张。此检查对包围盒采取保守策略；现场遮挡再由实际掩膜筛查。建筑框来自地图只读接口。[CARLA 世界包围盒说明](https://carla-ue5.readthedocs.io/en/latest/tuto_bounding_boxes/)

## 如何判定一张裁图可写

源相机为 1024×768、水平 FOV 70°，动态模糊关闭。RGB 和原始实例图按同 tick、时间戳、内外参对齐。每辆车都通过移开再放回的差分来校准实际实例 ID；原始实例图、映射、独立 0/255 PNG 和 ignore PNG 均落盘，空掩膜也有文件。

`bbox_xyxy` 为可见掩膜的紧框，右下角为排他边界。将八个实测 3D 框顶点投影到当前相机，取二维凸包。凸包与画面交集的连续面积除以原凸包面积得到 `projected_in_frame_ratio`。可见实例在画内凸包中的像素数除以栅格化画内凸包像素数得到 `mask_fill_ratio`。填充率包含正常车身轮廓和遮挡的影响，是遮挡代理量。它不能还原被遮去的具体部位。

| 等级 | 判定和用途 |
|---|---|
| clean | 有可见掩膜、未触边、投影完整、填充率至少 0.55，且下降帧至少 4,800 px、orbit/probe 至少 6,000 px。进入逐车可用索引。 |
| truncated | 可见掩膜碰边或投影出界。预览标 EDGE，保留原帧以便调查。 |
| occluded_or_weak | 投影完整但像素或填充率不足。预览标 OCCLUDED / WEAK。 |
| absent | 看不到该车。保存全零掩膜。 |

首张下降图要求所有车辆 clean。三阶段对每辆车分别要求至少 65% clean；任一观察的投影入画比例低于 0.65、填充率低于 0.22、或像素不到本阶段门槛的 20%，整场拒收。orbit 和 probe 分别按车身真方位排序，含跨 ±180° 的最大空档均不超过 65°；每个 clean orbit 还需有角差不超过 30° 的 clean probe。所有阈值可在新配置中调整。pilot 的 `validation.json` 分车给出各阶段等级计数、占比、clean 角度与最大空档。

## 文件与接入

- `dataset_manifest.json` 保存冻结配置、配置与源码 SHA-256、预检结果、候选点、划分、尝试日志和成功 cases。仅遍历 `cases` 训练。通过校验的根元数据哈希在 `dataset.sha256.json`。
- `splits.json` 按背景记录 train/val。`validation.json` 记录准入结果。默认完整采集须八场均通过；退出码 2 表示仍有场景未收齐。
- `attempts/<scene>/attempt_NN/scene.json` 保存相机内参、请求及落地后的车辆 6DoF（x、y、z、pitch、yaw、roll，以米和度计）、中心、八点、校准与整条轨迹。`frames.jsonl` 保存实际相机 6DoF、每车姿态、方位、掩膜、质量与阶段。`audit/observations.jsonl` 关联同步 RGB、原始实例图和摘要。图像路径相对于数据集根目录。
- `streams.json` 给出每车按时间排序的 clean 主路径写入 ID、独立 clean probe ID、每个写入的最近 clean probe 和角差。训练端使用 `descent/orbit` 作为写入，`probe` 只作查询。数据沿用现有帧和掩膜字段；旧双车往返入口有二车断言和离散图依赖，使用本数据时应从该索引读取 3～4 个身份。
- 每次完整拍完路径都会生成 `quality.json`，即使后来因覆盖不足被拒收。可在失败目录据此定位具体车辆、阶段、缺失角区和等级分布。
- `failed/<scene>/attempt_NN/` 保留失败的原图、局部日志以及 `failure.json`。拒收前写入的 JSON 保留当时的路径前缀，见 `recorded_path_prefix`。原始 RGB 重复、主/查相机位置重合、掩膜与校准不匹配、标注或文件损坏均会使验证失败。预览是派生文件，不作为训练输入。

## 恢复及测试

### 整轮采集结束，部分背景已耗尽重试次数

当 capture 输出 `5/8 backgrounds accepted` 这类结果时，退出码为 2。默认 validate 和 preview 要求全场通过。以下命令核验已封存的部分采集并生成已通过场景的预览，可用于提交 `4257ed2` 产生的数据。

```bash
cd /mnt/fast18/sunbo/DINO
git pull --ff-only origin codex/evidence-memory-v1
conda activate carla10
python capture_multicar_descent_orbit.py --stage preview --allow-partial
```

部分预览位于 `data/multicar_descent_orbit_v1/preview_partial/index.html`，页首显示已通过数和计划数。同步整个数据目录以查看原始 RGB。单独执行 `--stage validate --allow-partial` 可以输出重算的质量统计，其中 `complete` 保持为 `false`。采集结束后才能使用部分审核，原始资产摘要、标注和根目录封存摘要都会核对。

补采使用新的 `data/multicar_descent_orbit_v1_recovery`。先核验来源，复制通过的场景及其此前的尝试记录，再为缺失组合重新分配出生点。训练与验证划分、车款、颜色、相机路径、遮挡要求和角度覆盖要求沿用原配置。新选点排除以前实际拒收过的出生点，保留背景间距和原有成功背景的全部备选点，按地面车位和低空环绕附近的静态净空排序。默认每个缺失背景最多 12 次拒收，可在创建新补采目录时用 `--attempts N` 设置。只有服务器采集与严格验证通过后，补采目录才能作为完整数据集使用。

```bash
cd /mnt/fast18/sunbo/DINO
conda activate carla10
python -u recover_multicar_descent_orbit.py && \
python capture_multicar_descent_orbit.py --stage validate --output data/multicar_descent_orbit_v1_recovery && \
python capture_multicar_descent_orbit.py --stage preview --output data/multicar_descent_orbit_v1_recovery
```

补采运行中断后使用 `python -u recover_multicar_descent_orbit.py --resume`。若新一轮也耗尽重试，先查其 `failed/` 中的 `failure.json`、`quality.json` 和 `frames.jsonl`；继续换点时用 `--source` 指向本轮目录，`--output` 指向另一个新目录。每轮 manifest 在 `recovery` 中记录来源摘要、沿用的场景及排除的出生点。原目录普通 `--resume` 仅在既有预算内继续。

### 采集过程中断

正常中断后，在相同代码、配置、地图和输出目录上用原 capture 命令追加 `--resume`（pilot 保留 `--pilot`）。恢复先复查已完成场景；中断尝试归档并从新的尝试编号重拍。每场默认最多 6 次质量或放置拒收，耗尽后保留日志。严重终止遗留 `.capture.lock` 时，先确认没有采集进程、世界已恢复空闲且无遗留 actor，再移除该输出目录的陈旧锁。世界恢复报错后，先检查失败目录中的 `scene.json` 与服务器状态。

本地模拟测试不需要 CARLA：

```bash
python -m pytest -q tests/test_multicar_descent_orbit.py
python capture_multicar_descent_orbit.py --stage dry-run --pilot
```
