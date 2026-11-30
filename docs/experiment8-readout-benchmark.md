# 实验八 · 固定原型的身份读出对照

用同一张查询和每辆候选车的一张固定原型，比较七行得分。只读取已采数据和冻结权重，输出写入新目录。

## 服务器运行

### scene_07 水平选图与三维选图的逐题对照

保留 `out/experiment8_readout_benchmark_gx94oenp` 的正式输出。两种选图共用 70 份 clean 查询和全部 clean 写入，每次从 A/B/C/D 的写入流各选一张。水平规则沿用原始相对方位角。三维规则从每辆车的标注中心指向相机光心，按车辆当帧完整旋转（pitch、yaw、roll）把单位向量变换到各自车身坐标系，再取两向量的球面夹角。并列时沿用写入顺序。这是使用真值位姿选图的诊断。

```bash
cd /mnt/fast18/sunbo/DINO &&
git switch codex/evidence-memory-v1 &&
git pull --ff-only origin codex/evidence-memory-v1 &&
conda activate dino-probe &&
python -u run_experiment8_view_direction.py --plan-only &&
python -u run_experiment8_view_direction.py --device cuda:0 --download-osnet
```

离线计划逐项核对归档的水平原型、裁图和图像摘要。两种规则的候选并集共 164 份单车照片，280 次候选选择中有 47 次换图。推理只需提取一次并集特征。水平组逐题核对归档的两种闭集预测和四个候选余弦分数（绝对容差 0.0001）。通过后才生成配对报告。

打开终端打印的新 `out/experiment8_view_direction_*/report.md`。OSNet 前景报告原错 6 题救回数、原对 64 题损失数；DINOv2 网格对应 12 题和 58 题。每种规则各有逐车成绩、平衡准确率和混淆矩阵。`questions.json` 保留两组原型、分数和预测，`gap` 是水平角差，`sphere_gap_deg` 是三维夹角，单位均为度。`summary.json` 保留四种答对／答错转移的全部查询 ID。`plan.json` 包含车身坐标系单位向量和输入摘要。

### 独立评测旧街景 17 题

在同一仓库和 `dino-probe` 环境中单独运行下列命令。第一条检查 36 张 RGB、37 张车辆掩膜，逐题要求查询和 A/B 两张原型均匹配原始哈希，并导出两套归档 Reader 的分数汇总和混淆矩阵。第二条在 17 题齐全后执行。可在两条命令都加 `--street-data /实际的完整数据根目录`。

```bash
python -u run_experiment8_readout_benchmark.py --cohort street17 --audit-street-assets &&
python -u run_experiment8_readout_benchmark.py --cohort street17 --device cuda:0 --download-osnet
```

审计输出到新的 `out/experiment8_street17_audit_*`。`asset_audit.json` 列出每个文件的所需及实际 SHA-256 和受影响题号。`archived_readers.md` 可独立阅读。缺图时审计以状态码 2 结束，保留该报告。完整推理使用归档 `skip_boundary` 水平近角原型和原配 logits，同表报告 OSNet 的前景、紧框、松框及 DINOv2 的均值、网格五种结果，另列 Reader 允许 Null 的结果。它有自己的结果目录，独立于四车对照。

### 只评测四车 scene_07

旧街景原图缺失时可独立完成四车的七种打分。此模式读取四车数据和冻结模型所需的归档，核验 70 份查询和选中的候选原型。两套 Reader 仍由原实验的权重清单校验。输出的混淆矩阵、平衡准确率和逐题改对改错均来自这 70 题。

```bash
cd /mnt/fast18/sunbo/DINO &&
git switch codex/evidence-memory-v1 &&
git pull --ff-only origin codex/evidence-memory-v1 &&
conda activate dino-probe &&
python -u run_experiment8_readout_benchmark.py --cohort scene07 --plan-only --verify-assets &&
python -m pip install "openvino==2025.4.1" &&
python -u run_experiment8_readout_benchmark.py --cohort scene07 --device cuda:0 --download-osnet
```

### 同时评测旧街景和四车

在已有实验七环境和原始数据所在的服务器执行。第一条 Python 命令会检查两组的原始 RGB、掩膜、紧框和哈希。正式推理也会执行这些检查。

```bash
cd /mnt/fast18/sunbo/DINO &&
git switch codex/evidence-memory-v1 &&
git pull --ff-only origin codex/evidence-memory-v1 &&
conda activate dino-probe &&
python -u run_experiment8_readout_benchmark.py --plan-only --verify-assets &&
python -m pip install "openvino==2025.4.1" &&
python -u run_experiment8_readout_benchmark.py --device cuda:0 --download-osnet
```

应分别打印 `street17: 17 queries, 2 candidates` 和 `scene07: 70 queries, 4 candidates`。已有官方 ONNX 时可用 `--osnet /绝对路径/osnet_ain_x1_0_vehicle_reid.onnx`。默认缓存到 `models/vehicle-reid-0001/`，只在显式指定 `--download-osnet` 且文件缺失时下载，核验 SHA-256 后使用。OpenVINO 在服务器 CPU 上以 FP32 执行，DINOv2 和原配 Writer/Reader 使用指定 CUDA 设备。现有模型通过之前实验所用的权重路径与哈希加载。

只核对选图时可运行 `python run_experiment8_readout_benchmark.py --plan-only`。这一步使用旧街景标注和正式归档，并重验四车场景的原始实例标注。若本机街景图片只同步了零字节占位文件，可用此模式查看题单。加 `--output 新目录` 可保存计划。原图挪到了其他位置时用 `--street-data` 或 `--multicar-data` 指定对应数据集的根目录。

## 两组固定题目

- **street17** 来自 `experiment8_identity_pairs_4y_n1y28/pairs.json` 中的 `clean17` 行，使用 `conditions.clean`，对应路线末步、全存库、跳过截边写入、真值方位选图。两个原型角差都在 25° 以内。A 普通车 11 题，B 警车 6 题。本组复用同一条件下正式归档的原配 Writer/Reader 三个 logits，分别来自 `7/7` 和 `100/100`。含 Null 的对照应恢复实验七 A 3/11、B 6/6 和第 100 轮 A 11/11、B 0/6。
- **scene07** 使用 `multicar_descent_orbit_v1` 中 `val/scene_07` 的 18 张留出 probe 原图，共有 A 警车 18、B Lincoln 18、C 普通 Charger 16、D Mini 18 份 clean 单车查询。每题分别在 A/B/C/D 的全部 clean 下降和环绕写入中，选与查询真实车身方位角圆周距离最小的一张。角差相等时取先到的帧。每辆车的原型独立由原配 Writer 从空状态编码。每个打分器都用同一顺序的 A/B/C/D 候选。
- 两组按各自的身份等权计算 macro recall。四车场景内多个裁剪共享同一张 probe 原图，适合做逐题配对分析。

## 打分和裁图

| 名称 | 输入与分数 |
|---|---|
| `experiment7`、`epoch100` | 原配 Writer 加 Reader，沿用正式黑底前景裁剪和特征管线。记录各车及 Null 原始 logits，分别做闭集和允许 Null 的决定。 |
| `osnet_foreground`、`osnet_tight` | 共用实例掩膜的最小外接矩形。前者把掩膜外像素置黑，后者保留原图背景。 |
| `osnet_loose` | 保留原图背景，按紧框的宽、高每边外扩 15%，在图像边缘截住。 |
| `dino_mean`、`dino_grid` | 冻结 DINOv2 ViT-B/14 最后一层 patch 特征，使用与 Reader 相同的黑底裁剪。对前景面积加权平均再做余弦，或在前景矩形的 4×4 网格中按双方共同非空格平均对应格余弦。没有共同非空格时回退到全前景均值余弦。 |

OSNet 使用 OpenVINO 直接载入 Open Model Zoo 发布的原始 ONNX。输入为 RGB 像素值 0–255，Pillow 双线性缩放至 208×208，转成 float32 NCHW。512 维输出做 L2 归一化，两图取点积。原始 ONNX 和转换后的 BGR IR 使用不同的通道约定。模型下载地址、哈希和转换参数均可对照官方清单。[模型卡](https://docs.openvino.ai/2023.3/omz_models_model_vehicle_reid_0001.html) · [官方发布清单](https://github.com/openvinotoolkit/open_model_zoo/blob/master/models/public/vehicle-reid-0001/model.yml)

## 如何看结果

完成后终端打印 `out/experiment8_readout_benchmark_*/report.md`。每次自动创建新目录，也可用 `--output` 指定尚不存在的路径。

- `report.md` 分组列出各车答对数、分母、macro recall、混淆矩阵和相对两套原配 Reader 的改对/改错数。四车另列 A→C、C→A 的混淆。矩阵行为真车，列为预测。余弦打分器只参加闭集比较，Reader 的额外 Null 结果单列。本轮只有已知身份查询，Null 计为错误。
- `street17_questions.json` 和 `scene07_questions.json` 每题一行记录（JSON 数组），包含真车、候选原型和角差、各打分器原始分数、各模式的预测。`plan.json` 提供原始图、掩膜及其哈希、裁剪范围与候选顺序，可按查询 ID 复查。
- `summary.json` 的 `vs_reader` 分别列出相对实验七和第 100 轮答对情况发生变化的查询 ID。`corrected` 为由错改对，`broken` 为由对改错。每次比较使用同一题、同一组候选和同一 Null 口径。
- `run.json` 记录运行状态、数据与模型摘要、设备和版本。正式结果以 `status=complete` 为准。
