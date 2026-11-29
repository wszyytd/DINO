# 车辆记忆全量回问训练

训练沿用旧车记忆模型和冻结的 DINOv2 前端。每条路线从空记忆开始，新图的 16 个 token 写入一次。有效写入完成后，把截至当步所有已写过车辆裁图的 64 个查询 token 批量拿来问。A、B 的历史都会被问到。裁图的身份只用于路由和交叉熵标签。查询不写进记忆。

每步先平均该步的查询损失，再对整条路线的有效写入步取平均。梯度沿整条记忆链传播。每批完整路线累计一次梯度，再用 AdamW 更新。没有新写入的返程重访跳过训练。冻结特征会在一次运行内缓存，并供所有实验组复用。

| 实验组 | 训练目标 |
| --- | --- |
| `initial` | 冻结原检查点，直接验收 |
| `fixed` | 每步用采集时的固定参考照片查询，作为同数据的固定参考对照 |
| `replay` | 每步写完后，用曾写入的全部裁图查询 |
| `replay_independent` | 全量回问，加上当前写入之前的独立照片查询。该候选必须已入档，查询照片来自路线外，且与任何路线写入的原图摘要不同 |

三组微调从相同权重开始，用相同训练背景、路线顺序、训练轮数和优化器更新数。留出背景不参与损失与选轮，统一验收最后一轮。独立题主要来自与当前视角邻近的另一张照片，距离之前所有观察都较远的视角只有少量样本。两种车辆资产在不同布局中复用。

## 服务器运行

复用已在服务器跑过的诊断计划。该计划含 8 条训练路线和 3 条验证路线。

```bash
set -euo pipefail
conda activate dino-probe
git switch codex/evidence-memory-v1
git pull --ff-only origin codex/evidence-memory-v1

PLAN=out/memory_retention_20261117_110524/plan.json
python run_memory_replay.py audit --plan "$PLAN"
RUN_MEMORY_REPLAY_CUDA_TESTS=1 python -m unittest tests.test_memory_replay_server -v

OUT="out/memory_replay_$(date +%Y%m%d_%H%M%S)"
python run_memory_replay.py train --plan "$PLAN" --output "$OUT" --device cuda:0
cat "$OUT/report.md"
```

如需重建计划，运行 `python run_memory_retention.py plan --output out/memory_retention_new` 并把 `PLAN` 指向新生成的 `plan.json`。默认三组微调各跑 30 轮、种子 7、每批 2 条路线。先跑通可加 `--epochs 1 --variant replay_independent`。扩到三个种子可加 `--seed 7 17 27`。固定参考图从训练场景的采集记录加载并校验文件摘要。

`report.md` 报告首次写入原图、历史原图保留率、独立照片写入前及写入后的表现。`summary.json` 标识运行是否完整。`<组名>-s<种子>/validation.json` 保存逐路线逐步分数；`last.pt` 保存微调后的模型权重。

## 车辆前景与记忆更新对照

在服务器仓库中激活现有 `dino-probe` 环境，运行 `bash run_foreground_memory.sh`。脚本用已有的 11 月 17 日诊断计划，先审计数据划分并运行 CUDA 数值测试，再执行下表的四组微调。默认 30 轮、种子 7。只检查完整流程可用 `bash run_foreground_memory.sh 1 7`，三种子实验用 `bash run_foreground_memory.sh 30 7 17 27`。也可以通过 `MEMORY_PLAN` 指向重建的同格式计划。

| 裁图 | 实验组 | 和上一组相比，改变了什么 |
| --- | --- | --- |
| bbox | replay_independent | 原始 RGB 框、原学习式更新、旧图回问＋写入前独立查询 |
| foreground | replay_independent | 同一裁框内仅保留 CARLA 实例掩膜的车身像素，背景填黑 |
| foreground | replay_prepost | 写入后再对当步未写入的独立照片计算身份交叉熵，包括首次有效观察 |
| foreground | ema_prepost | 将学习式 Updater 和门替换为固定槽 EMA，两组的初始 Writer、Reader 和评分头权重相同 |

需要单独验证是否只记住第一张或最近一张时，使用 `--variant ema_prepost`，分别设置 `--ema-decay 1`（每车保留第一次有效观察）或 `--ema-decay 0`（每车保留最近一次有效观察），其余训练条件保持相同。

观察和查询两侧采用同一抠图规则，再走各自原有的冻结编码分支。空间位置、裁框和池化分辨率一致。每种裁图在一次运行内只编码一次，特征供各组和各随机种子共用。预处理会校验原图、全分辨率实例掩膜的摘要与尺寸。前景用仿真真值给出，实验衡量的是理想分割条件下的身份匹配。

三项损失各自先对单步查询、再对有该项监督的路线步平均。两个 prepost 组均使用历史回问、独立 pre、独立 post 三项，权重默认为 1、1、1。独立照片来自路线外，始终只查询。EMA 首次直接保存 Writer 的 8 个槽，之后使用旧槽 × 0.8 ＋ 新槽 × 0.2，无观察时保持旧状态。这里保留原 Reader 所需的槽向量尺度。EMA 的 Writer 和 Reader 仍参加相同监督下的微调，固定的是更新公式。两个系数可通过单独训练命令的 `--ema-decay` 和 `--postwrite-weight` 设置。

脚本打印新建的 `out/foreground_memory_*` 目录。其 `bbox/report.md` 和 `foreground/report.md` 中第二张表比较双方车辆均已建档时，**同一张独立照片**在整帧写入前后的正确数、由错变对、由对变错，以及旧角度独立照片的保留情况。`paired_independent.by_candidate` 保留 A/B 分项；`groups.new_view.help/harm` 使用只跳过目标车本次写入的另一种干预。不同步数可重复查询同一张照片。每个组的 `last.pt` 记录模型配置及裁图模式，恢复时使用 `dinoexp.replay_matcher.build_replay_matcher(checkpoint["config"])`，再严格加载 `checkpoint["model_state"]`。

## 实验八 · 无遮挡车辆上的 Writer 槽竞争

### 使用已有车辆框的离线预实验

服务器在 `dino-probe` 环境运行 `bash run_experiment8.sh --offline`。默认 30 轮、种子 7。数据来自 `data/fixed_height_similar_20261104` 已保存的环绕照片。脚本逐张核对入选照片与目视筛选时的文件摘要，读取车辆框内的原始 RGB，全程可在 CARLA 关闭时运行。

入选标准是整辆车入框，车身上没有明显的树枝、栏杆、广告牌或其他车辆遮挡。仅采用 refA 采集批次中的 A、B 两辆车，refB 会重复相同机位。每个地点使用三个车辆组合，包括同色不同车型、同车型相近车色。位置 42 用于微调，位置 64 用于验证，每条序列写入 8 次。共 162 张车辆裁图，来自 81 张双车原图。训练有 48 张写入图、30 张独立查询图，验证有 48 张写入图、36 张独立查询图，其中 30 张可以做写入前后的配对比较。两种 Writer 共用照片、顺序、初始化和损失。查询用另一个机位，按每辆车的真实位置计算方位差，要求不超过 25°。

输出位于脚本打印的 `out/experiment8_offline_*/bbox/`。每条序列的 `data/<采集组>/review.jpg` 展示实际输入、用途与角度。输入保留框内路面，质量依据目视筛查。验证地点只有一个，应同时查看普通 Writer 和竞争 Writer 的独立查询、旧视角回问与各序列结果。A、B 是控制实验里的两个视角，A→AB→ABB 能检查写入第二个视角后对第一个视角的保留情况。固定机位间隔限制了对照覆盖，报告中的分母按实际可选历史计算。此预实验的正确率单独解读。

验证集的 6 个“车辆与序列”组合均支持 A、B、AB、BA 和 ABB。按实验八原有的近角 25°、远角 45°阈值，成套 AA/BB 等张数对照的覆盖为 0。用这批数据可以检查增加视角后能否记住旧视角；仅凭 AB 相比单张的变化，还不能判定增益来自视角互补。

### 重新采集前景数据

服务器切到 `codex/evidence-memory-v1` 并更新，在 `dino-probe` 环境运行。首次采集需要空闲的 CARLA 会话，地图为 `Town10HD_Opt`，默认连接本机 2000 端口。

```bash
bash run_experiment8.sh           # 30 轮，种子 7
# bash run_experiment8.sh 1 7    # 流程检查
# bash run_experiment8.sh 30 7 17 27
```

首次执行会在 `data/experiment8_clear_orbits_v1` 重新采集。两辆白色车（普通 Charger、警用 Charger）分别放在同一地图锚点上方 220 米，固定车身、绕车拍摄。每个位置对两辆车使用相同的相对相机设置。每车共 16 个写入机位，覆盖四个方位，每个写入机位都配一张单独拍摄的查询图。查询机位的水平方位偏移 4°～8°、仰角增加 3°、距离增加 0.6 米。8 个位置训练，另外 3 个位置验证，共 704 张 RGB 图。模型一次收到两辆车在相应步的前景，各自来自单车拍摄。验证衡量这两种已知车辆在新机位下的识别与记忆。

每张照片同步采 RGB 和真值实例掩膜。移走车后在原机位采空场深度，检查覆盖整车三维框投影和可见掩膜的矩形。矩形内所有像素的背景都须比车辆最远角点远至少 1 米，车身完整入框且至少有 8192 个前景像素。检查覆盖掩膜内部的洞。保存 RGB、掩膜、检查区域的 16 位深度图和相机位姿，深度单位为毫米，超过 65.535 米的值饱和。训练前逐张复核。验证集前景缩略图在 `data/experiment8_clear_orbits_v1/validation_foregrounds.jpg`，每行一辆车的四个方位，写入图与对应查询图左右成对，图下标有水平方位角。单个位置采集完成后保存进度。再次运行时会复用已完成的位置，完整数据通过复核后可直接重复训练。

在 `dino-probe` 中运行脚本即可。首次采集时，当前 Python 如果缺少 `carla`，脚本会用已有的 `carla10` Conda 环境采集，随后用 `dino-probe` 训练。已采好的数据直接在训练环境复核。自定义采集解释器可设 `CARLA_PYTHON=/path/to/carla/env/bin/python`。连接其他端口或主机可设 `CARLA_PORT` 或 `CARLA_HOST`。单独采集用 `conda run --no-capture-output -n carla10 python -u capture_clear_memory.py capture`，单独复核用 `python capture_clear_memory.py audit`。旧街景实验可按历史提交 `4537018` 复现。

每个种子的普通 Writer（`replay_prepost`）和竞争 Writer（`competitive_prepost`）共用原有 region-sequence 初始检查点、前景裁剪、同一组新序列和三项 prepost 损失。竞争版只在 Writer 的每个注意力头内沿槽做 softmax，排除无效输入，再对每个槽按有效输入权重求加权平均。首次写入照常由 Writer 初始化记忆，之后调用原 Updater 和门控。`initial` 是微调前的普通 Writer。

打印的输出目录下，`report.md` 保留与实验七一致的指标。`writer_report.md` 另列每条路线的新查询、旧角度回问、独立旧查询数和遗忘次数。先看新、旧查询同时正确的数量以及旧查询从对变错的次数，再结合注意力和槽间余弦解释变化。不同种子、路线及重复回问分别解读。

控制实验的 A、B 是同一辆车相隔较远的两个观察角度，具体方位随路线变化。每条留出路线每辆车最多选一对，依据方位和可用的非重复照片确定，不使用模型分数。沿用计划的角度阈值（默认近角 25°、远角 45°）。两张独立查询不参与写入，同一对象的所有历史共用同一份干扰车记忆。A、B 单图测首次识别；AB、BA 测顺序；matched-AA、BB、AB、BA 用同时具有两种单角度双图对照的同一批案例。AB 后最多再写三张不同的 B 角度照片，每次重问原来的 A、B 两张查询。覆盖不足的路线或长序列按实际例数报告。

### 离线预实验的逐题复核、对称写入与水平翻转

在服务器的 DINO 仓库、`dino-probe` 环境中执行下列命令。输入是 11 月 25 日已完成的运行目录。一次执行会先打印三个模型的原有逐题结果，再用普通 Writer 的 `last.pt` 做推理。

```bash
python run_experiment8_followup.py out/experiment8_offline_20261125_091046_37t0gB/bbox
```

只回查原有结果时，可单独执行 `python exp8_case_table.py out/experiment8_offline_20261125_091046_37t0gB/bbox`。这条命令只读 JSON，用 CPU 即可。表中列出首步原图和独立图的三个类别分数、每条路线按真实身份统计的预测，以及改变写入历史后同一题由对变错、由错变对的次数。

新推理使用地点 64 的全部三组车辆。自然序列保留原顺序，报告首步 6 张原图、首步 6 张独立图和全部 36 张独立图。首先核对 42 次未翻转判定和旧验证输出是否一致。每次提问共用同一记忆，分别读原图和水平翻转图，第三种判定将 A、B、Null 三个原始分数逐项取平均。镜像同时改变车身、阴影和背景，判断变化只能说明输入方向影响了读出。三种读法共用一个题号。

对称实验中，两辆车都使用 F = 00、F′ = 23、R = 12、R′ = 13 写入；分别执行 F、R、FR、RF、FF′、RR′ 六种历史。新协议的查询固定为 01、22（车头）和 11、14（车尾）。部分机位在旧协议中的用途不同，脚本从裁图重新编码。每条历史、每种方法共 24 道题。每辆车预先配好两对车头／车尾题（01、11）与（22、14），共 12 对。按两个方向都答对计一次。三组车辆共享机位，输出中记录每辆车每道题到其写入照片的实际角度差。25° 限制适用于同方向两张写入图，以及查询到该方向两张写入图中较近的一张。单张历史可能与某道题相距更远。

| 方法 | 如何使用同一份普通 Writer 和 Reader |
| --- | --- |
| `last` | 把当前历史最后一张照片单独写入空记忆，每车保留 8 个槽 |
| `gallery` | 每张图分别写入空记忆。同一辆车的两组槽拼成 16 个槽交给 Reader，单张条件为 8 个槽。Reader 原先按 8 槽训练，这项结果衡量此种固定读法 |
| `memory` | 每车保持 8 个槽，使用原模型门控依次更新 |

新结果在原运行目录下单独的 `followup_*` 文件夹。`cases.txt` 为原结果逐题复核，`report.txt` 包含对称实验按车型组合的分数与同题转对／转错计数，`questions.json` 含每题原图、翻转和平均的三类分数。`summary.json` 记录权重及数据版本、原结果重放一致数和汇总。身份正确率计入 Null；分数差为目标车分数减去另一辆车分数。若重放一致数低于 42/42，应先用 `saved_original` 和 `scores.original` 查明差异，再与旧报告比较。

每组子目录的 `view_pairs.json` 保存选图、顺序、方位及逐题决策和分差。`writer_maps.json` 保存自然路线逐次写入的各头聚合权重、有效位、槽间余弦和逐槽实际更新范数，竞争组还保存第二次归一化前的分配权重。`writer_heatmaps.png` 显示每条路线第一个样本，横轴是连续索引的输入 token，纵轴是槽，灰格表示无效输入，蓝色越深聚合权重越大。各组用一致样本及色标。

### 固定高度车辆抠图对照

在服务器 DINO 仓库的 `dino-probe` 环境执行 `bash run_experiment8_cutouts.sh`。默认对照为 `out/experiment8_offline_20261125_091046_37t0gB/bbox`。若原运行放在别处，可将其 `bbox` 目录作为第一个参数。脚本在新的 `out/experiment8_cutouts_*` 目录运行，全程使用已有环绕照片。

服务器为全部 162 张原图自动生成掩膜。对每张照片都使用原采集记录的车辆框，通过 COCO Mask R-CNN ResNet-50 FPN V2 的汽车掩膜头预测前景，再用 GrabCut 细化边缘并取最大连通区域。写入与查询都保留掩膜内的原始车身 RGB，把框内其余像素设为黑色。`data/<采集组>/cutouts.jpg` 展示每张原裁图和实际输入，`data/dataset_manifest.json` 记录分割方法、权重和掩膜索引的 SHA-256。

分割步骤使用 PyTorch、与其匹配的 torchvision（含检测算子）以及 OpenCV（`cv2`）。首次运行会从 PyTorch 官方地址下载 COCO 分割权重并校验完整 SHA-256。离线服务器可设置 `EXPERIMENT8_MASK_WEIGHTS=/实际路径/maskrcnn_resnet50_fpn_v2_coco-73cbd019.pth`。若分割依赖位于另一环境，可设置 `EXPERIMENT8_SEGMENT_PYTHON` 为该环境的 Python 路径，训练和评测仍使用当前的 `dino-probe` 环境。

实验沿用车辆框基线的起始权重、优化器、种子 7 和 30 轮训练，分别微调普通 Writer 与槽竞争 Writer。最后用普通 Writer 在相同的 36 张独立查询上逐题比较三种条件。

| 条件 | 使用的记忆权重 | 写入和查询的输入 |
| --- | --- | --- |
| 原车辆框基线 | 原车辆框训练权重 | 原车辆框，读取原运行保存的逐题分数 |
| 仅改变输入 | 同一份原车辆框权重 | 黑底车辆前景 |
| 抠图训练和推理 | 同一起点，用黑底车辆前景重新训练 | 同一批黑底车辆前景 |

主比较使用原始方向查询。水平镜像和分数平均另外报告。训练结果见 `foreground/report.md`，对称写入和三组配对结果见 `followup_*/report.txt`，每道题的分数见 `followup_*/cutout_comparison.json`。单独重跑推理可执行 `python run_experiment8_followup.py <新运行>/foreground --compare-bbox <旧运行>/bbox`。

### 普通 Writer 从同一起点训练 100 轮

在服务器 DINO 根目录激活 `dino-probe` 后运行：

```bash
python -u run_experiment8_long.py
```

默认输入是 `out/experiment8_cutouts_20261127_084108_Cmx6Mi` 里的自动抠图、训练配置和原第 30 轮验证记录。若移动过该目录，用 `--baseline <原运行根目录>` 指定。实验从原始 region-sequence 种子 7 检查点开始，只训练普通 Writer，全程使用同一个 AdamW 优化器，地点 42 用于训练，地点 64 用于验证。输出到新的 `out/experiment8_long_*`，开始时会打印确切路径。

| 输出 | 读法 |
| --- | --- |
| `report.md`、`run.json` | 四个检查点共用的对照报告与完成进度。第 30 轮核对原来的 26/36、36 次逐题判定、三个候选分数的最大绝对差，以及原权重文件可用时的逐张量相等性。数值差异会如实记录，后续检查点继续运行。 |
| `train.json` | 每轮按训练路线记录总损失、历史回问 CE、写前独立查询 CE、写后独立查询 CE。这里的数值来自该路线当时参与的优化批次。 |
| `epoch_030`、`epoch_050`、`epoch_075`、`epoch_100` | 各自的 `last.pt` 是该轮普通 Writer 权重。`summary.json` 另存使用该轮同一份权重在三条训练路线上重算的损失，以及按组、写入顺序和查询方向汇总的成绩及分差。 |
| 各轮的 `validation.json` | 自然路线的全部查询，含写后 36 题、能在写前写后配对的 30 题和旧视角回问。 |
| 各轮的 `questions.json`、`gates.json` | 对称车头车尾实验的 24 题 × 2 种顺序，每题包含六种读法的原始分数（按该行 `candidates` 的顺序，再加 Null）、目标车减对手的分差、原方向判定及温度 1 的目标概率。每次第二写还记录每辆车的 8 个门值、每槽候选和最终更新相对旧槽的位移范数。 |

FR 为先车头（机位 00）后车尾（12），RF 为反向。两车写入相同历史，查询机位 01、22、11、14。重点查看 `pair1`、`pair2` 的车头和车尾，表里 `previous` 单存第一张，`written` 单存第二张，`proposal` 是实际 Updater 的门控前输出，`updated` 是真实门控后的 8 槽。`score_mean` 对两次单存分别得到的 A、B、Null 三个分数逐项平均后判定。`gallery` 把两张独立写出的 8 槽拼成 16 槽，由同一个 Reader 打分。四个中间状态都使用同一个查询和 Reader，两辆候选车同步切换到对应状态。报告单列近色 Lincoln B 的 11、22 两题。可结合分差与门值判断变化出现在哪一步；单看某一步答错，还无法区分编码器、Writer 和 Reader 各自的贡献。

### 四张照片逐步写入

在服务器仓库根目录激活 `dino-probe` 后运行 `python -u run_experiment8_four_views.py`。默认读取 `out/experiment8_long_6e8fu81r` 中的 30、50、75、100 轮普通 Writer 权重和运行记录指向的自动抠图数据。若已移动文件，可用 `--checkpoints <长训练运行根目录>` 和 `--baseline <原自动抠图运行根目录>` 指定。四个检查点共用这一次提取的验证特征。

| 每车写入顺序 | 写入机位 | 留出查询机位 |
| --- | ---: | ---: |
| 正车头 | 00 | 01 |
| 左前侧 | 20 | 21 |
| 左后侧 | 16 | 15 |
| 正车尾 | 12 | 11 |

只使用地点 64 的三组已有验证车。两辆候选车的历史同步，每步都问同样的四个方向。按上表重新分配写入与查询角色，用每辆车实际方位检查角差，并检查写入和查询原图互斥。地点 42 现有抠图子集缺少部分指定机位。本次比较衡量已有权重在推理时从 1 张到 4 张的变化。

每个检查点有 24 张不同的查询裁图，重复提问四次，共 96 条逐题记录。结果在 `out/experiment8_four_views_*/report.md`。关注 `pair1+pair2` 的方向命中数、已写旧方向和本步新方向各改对或改错多少，以及四个方向同时认对的车辆数。只存最近一张、已见单图候选分数平均和逐张分存均使用相同历史前缀。递归记忆保持每车 8 槽，分存对照最多每车 32 槽。第 1～3 步总分包含尚未见过的方向。

`run.json` 保存实际选图、方位差与权重摘要。各检查点的 `questions.json` 保存历史、候选顺序和 A、B、Null 分数，第 2～4 步另有旧记忆及门控前候选的分数。`gates.json` 保存这三步各车的逐槽门值。

### 8 槽平均与冻结 Writer 的 gallery 训练

在服务器仓库根目录、`dino-probe` 环境中依次运行以下两步。两个入口各建独立的输出目录。

```bash
python -u run_experiment8_four_views.py && python -u train_experiment8_gallery.py
```

第一步复用四个检查点、相同查询和原 Reader。表中的 `slot_mean` 把每张单独写出的同编号槽做累计算术平均，每车始终 8 槽。`score_mean` 则分别查询每张照片后平均 A、B、Null 三个分数。两种方法均按写到第几张逐题计分。

第二步从第 100 轮普通模型的全部权重起步。冻结编码器、初始槽、Writer、Updater、门控和 Null 分数，优化 Reader 和 match 打分层。两车的每张照片都从空记忆独立写成 8 槽，再把所选机位的槽拼起来。训练使用已抠图的地点 42 三条路线，写入／独立查询机位为 21/22、00/01、03/04、05/06、07/08。以写入方位计，A 车跨度约 129.5°，B 车约 172.1°。地点 42 的训练查询缺少与地点 64 左后侧、正车尾相对应的方位。

每轮每条路线各用一个两图、三图、四图组合，同时考两辆车在组合内每个机位对应的独立查询。每种长度的组合打乱后轮流使用，默认 30 轮内同长度的每个组合出现次数相同。候选两车共享相同的机位集合。交叉熵监督车辆身份，模型只接收查询特征和槽特征。损失按三种长度等权平均，种子 7，AdamW 学习率 0.0001，权重衰减 0.01，batch_routes 为 2。三条路线每轮更新两次，默认共 60 次。第 100 轮权重的选择已参考地点 64 的早期结果，这轮在同一地点的比较属于探索性验证。

在 `out/experiment8_gallery_reader_*/report.md` 分别查看训练前后 pair1、pair2 的四方向成绩。每车都查同样的 01、21、15、11，各组每条件 8 题。重点比较完整四图（32 槽）、同时从两辆车各去掉同一张后的四种条件（各 24 槽）、以及只存某一机位。`before_questions.json` 与 `after_questions.json` 记录每题每个条件的实际机位、A/B/Null 分数、判定和分差；抽去图片后的分差变化量为三图分差减四图分差。`train.json` 记录各轮选图、各路线损失和优化步数，`last.pt` 保存最终完整模型权重。

### 补后半圈训练视角

在服务器的 `dino-probe` 环境运行以下命令。分割的权重和流程与原抠图一致，候选图来自地点 42 原始记录。该步骤为 17 和 10 的各组六辆车生成原图／掩膜对照。可用 `--weights` 指定原权重文件，或在只准备 17 时加 `--skip-camera10`。

```bash
python -u prepare_experiment8_gallery_rear.py --output out/experiment8_gallery_rear_review
```

检查 `out/experiment8_gallery_rear_review/pair*_location0_refA/cutouts.jpg` 中的原图与抠图。三组车的机位 17 均符合原遮挡筛选要求后，用下列命令运行主实验。只有当机位 10 的两辆候选车在三条路线均通过检查时，才在训练命令末尾加 `--include-rear10`。

```bash
python -u train_experiment8_gallery.py --rear-review out/experiment8_gallery_rear_review
```

训练复用 16 和 11 的已有抠图写入记忆，16 配独立查询 17。默认 11 只提供车尾槽，加 `--include-rear10` 后用 10 查询车尾。2、3、4 图训练组合各含至少一张旧训练视角和至少一张后半圈视角，只用各组合内已配对的独立查询。Writer 从原第 100 轮权重加载并冻结，只有 Reader 和 match 有梯度。学习率和种子、每批 2 条路线、30 轮和 60 次参数更新均与首轮一致。

结果写到 `out/experiment8_gallery_rear_*`。报告包含训练前、第 20、25 和最后一轮的地点 64 同题评测。比较 `prefix_4`、`single_12` 和 `drop_12` 的车尾成绩与分差，并结合 `drop_00`、`drop_16` 查看抽图对前后方向的影响。服务器报错或掩膜未通过检查时回到准备步骤，可为下一次准备指定新目录。

### 冻结 DINOv2 的四视角路由

在服务器仓库根目录启用 `dino-probe` 并运行。

```bash
python -u run_experiment8_view_routing.py
```

使用原第 100 轮普通模型和地点 64 的 24 道四视角查询。写入图和查询图用相同的裁图预处理与冻结 DINOv2，取所用最深层的非填充 patch 特征平均并做 L2 归一化。每张查询对同机位两辆候选车的余弦相似度求平均。硬路由按最高平均相似度为两车共同选择一个机位，Reader 分别读取两辆车该机位各自的 8 槽。软路由使用温度 0.05，把每个机位独立获得的 A、B、Null 三个原始分数分别按共享权重求和。

`out/experiment8_view_routing_*/report.md` 记录分组的方向命中、身份准确率、四图 gallery、固定单图和按已知同方向选图的诊断对照。抽走一张时从两车同时去掉该机位，然后重新路由。逐题的候选余弦、选择结果、权重和 Reader 分数在 `questions.json`。方向配对元数据用于验收与同方向单图对照。

#### 前景池化与空间排列对照

```bash
python -u run_experiment8_view_routing.py --compare-pooling
```

这轮在一次编码和 Reader 打分中比较三种描述符。

- `global_mean` 复用前一轮的非填充 patch 平均。
- `foreground_mean` 根据现有实例掩膜计算每个 DINO patch 的前景覆盖率，并用覆盖率加权平均。只按掩膜计算前景面积，车身内的深色像素同样参与。
- `foreground_grid` 把掩膜紧框映射到统一 4×4 网格，每格按其中的前景覆盖率池化和 L2 归一化。查询与记忆比较双方同时有前景的对应格，平等平均这些格子的余弦。若一对图没有共同有效格，使用该图对的 `foreground_mean` 相似度。

三种描述符使用同一输入裁图、DINOv2 patch 特征及单机位 Reader 分数。掩膜作用在特征池化阶段。总报告在 `out/experiment8_view_pooling_*/report.md`，逐组列出四方向命中、身份变化和各写入机位的平均相似度。各方法子目录保留逐题 JSON 与抽图报告。

### 固定容量长序列记忆

在服务器仓库根目录启用 `dino-probe` 后运行。

```bash
python -u run_experiment8_prototype_memory.py
```

复用第 100 轮 Writer、Updater 和 Reader，使用原抠图数据。去重阈值只从地点 42 三组车的原写入图校准。按相同车辆的相对方位，将角差大于 0° 且至多 25° 的图对标为重复，将至少 45° 的图对标为新视角。选择使两类正确率平均值最大的前景 4×4 相似度阈值，同分时选择较高阈值。9 个近角度图对都来自前向机位，具体分布见 `calibration.json`。

地点 64 每辆车使用 10 张独立写入图，`01、21、15、11` 始终留作查询。两辆车交替各写一次，使用不同的机位顺序。两个序列各有 20 步，第一步仅一车进入记忆，从第二步开始重复查询。第一种序列在第 8 步之前先看到四个测试方向，再追加相近机位。第二种序列前段重复车头，两辆车在第 13、14 步各自第一次写入车尾。训练与验证角色由原计划按地点划分。

对照包括原递归 8 槽、每车最多 4 个原型的 FIFO、按相似度去重的 keep/mean/latest，以及全存。每个原型各存一组 8 槽和一份前景描述符。同方向图与最近原型的相似度达到阈值时，keep 保留原型，mean 平均同编号槽并累加各有效格的单位向量，latest 用新图替换原型。低于阈值且满仓时，三个去重组在本轮记为拒收。FIFO 逐张替换最旧原型。四槽和全存组分别为两辆候选车选原型，再用同一 Reader 判身份。

输出至 `out/experiment8_prototype_memory_*`。先看 `report.md` 的四方向覆盖点和末步分数，以及第二种序列车尾到来前后的正确题数。`writes.json` 保留所有原型操作，`questions.json` 保留同题随写入步数的判定、分差和所选原型。用于测试回放的只读特征缓存独立于每车的在线原型容量。

#### Reader 逐原型取最高分与双向去重

```bash
python -u run_experiment8_prototype_memory.py --reader-dedup
```

复用相同的两条交替写入序列、每车四格的容量和第 100 轮权重。新分支从地点 42 的原写入图对分别校准 4×4 与 Reader 判重阈值。Reader 判重以两次交叉读取的身份原始分较小者为准：新照片作为查询读旧原型，再用旧照片的查询特征读新原型。选最高双向分的旧原型，过阈值时保留旧原型。反向读取使用旧照片的查询特征，本轮在离线回放中预先编码。如果用于在线固定容量记忆，需要把每个保留原型的查询特征也计入容量。

| 对照 | 写入 | 查询 |
| --- | --- | --- |
| `grid_keep_4x4` / `grid_keep_max` | 两组共用 4×4 去重后保留旧图的库 | 对比 4×4 先选一组与逐原型打分取最高 |
| `reader_keep_max` | 双向 Reader 去重，满仓且判新时拒收 | 逐原型打分取最高 |
| `reader_replace_max` | 双向 Reader 去重，满仓且判新时比较五份原型 | 逐原型打分取最高 |
| `unlimited_4x4` / `unlimited_max` | 两组共用全存的库 | 对比 4×4 先选一组与逐原型打分取最高 |

取最高分时，A、B 分别从各自的原型中取最大原始身份分，再和同一个 Null 分比较。满仓腾位组从四份旧原型加一份新原型中找双向分最高的一对，保留较早的完整原型，移除较晚的一份。如果较晚的一份正是新原型，记为拒收。

总报告在 `out/experiment8_reader_prototype_*/report.md`。`held_out_pairs.json` 保存地点 64 同车写入对的真实角差、双向原始分和 4×4 分，用于事后核对近角度与前后反面。每步实际用了哪个原型见 `questions.json`。判重和腾位过程见 `writes.json`。

#### 位姿拆分与前后反面诊断

```bash
python -u run_experiment8_prototype_diagnostics.py
```

默认先跑位姿拆分，再跑前后反面测试。可用 `--stage pose` 或 `--stage opposites` 单独运行。两阶段使用已抠图的地点 42 和 64，无需重采照片。结果目录为 `out/experiment8_prototype_diagnostics_*`。

- `pose/report.md` 有六组对照。前四组分别用视觉或真实方位判重、用视觉或真实方位选原型，满仓且遇到新方向时一律拒收。第五组用真实方位判重和读取，满仓时用圆周角差最小的一对腾位，保留较早的原型。第六组不限容量，按真实方位读取。位姿取模拟器相对于车身的真实方位，角差按 360° 计算。位姿读取对两辆车使用同一个查询方位。每题同时记录两车最小可用角差、实际读到的角差和最终身份结果。
- `opposites/report.md` 对比第 12 层 4×4 平均、同层最不相似的四个共有格、第 3、6、9 层的 4×4 平均。写入测试中，所有替代分数作为现有第 12 层 4×4 的第二道筛选。各阈值只在地点 42 校准，并在地点 64 分别报告近角度正确合并、反面误合和其他新视角误合。读取测试在每车全存 10 张图的条件下比较各分数的原始排序，专列三组 `B/11` 查询在两个候选图库里的 `12、22、23` 分数及首选机位。读取排序检验不使用写入阈值。

#### 单图有方向视角预测

```bash
python train_experiment8_view_heading.py --audit-only --allow-incomplete-val
python -u train_experiment8_view_heading.py --hflip --allow-incomplete-val
```

遍历多场景清单里 8 个训练场景的完整 200 帧网格。每帧的两台车分别检查，只用标注有效、实例掩膜存在、车身未触及画面边界且至少有 8192 个可见像素的车辆。依据相机在车身坐标系中的相对位置生成方位角，车头为 0°，车尾为 ±180°。输入用实例掩膜抠出车身，再按前景区域排成保留空间顺序的 4×4 DINOv2 第 12 层网格。逐格降维后展开，送入小型 MLP，训练单位向量 `(sin θ, cos θ)`，损失为 1 减两单位向量点积。`--hflip` 在特征提取前同步水平翻转裁图和掩膜，并取反标签的 sin 分量。仅训练划分增广。

沿用采集清单按背景留出的多场景验证集。地点 64 的 84 张现成抠图另作验收，报告同时按 Charger、Lincoln 和三组车辆分开统计。默认 40 轮，使用末轮权重。`--allow-incomplete-val` 只允许跳过本地缺失文件的多场景验证案例。训练案例及地点 64 都必须齐全。若服务器保有完整验证集，开关仍会使用全部可读案例。`--audit-only` 只检查数据与划分，无需加载模型。

结果在 `out/experiment8_view_heading_*`，包含朝向头权重 `last.pt`、逐图预测、训练曲线和 `report.md`。报告给出平均及中位圆周误差、误差 ≤25° 和 ≥135° 的比例，并复查 `B/11` 对两车各自的 10 图原型库时，`12` 是否排在 `22/23` 前以及全库首选。这里只测朝向预测和选图，固定容量读写及腾位留待回放实验。

#### 预测朝向四格回放

在服务器仓库根目录启用 `dino-probe` 后运行。

```bash
python -u run_experiment8_heading_replay.py --heading out/experiment8_view_heading_mj9xvonn/last.pt
```

直接读取末轮朝向头，复用地点 64 的原始抠图、两条各 20 步的写入序列和第 100 轮 Writer、Reader。所有方法共享同一批查询，无需训练。预测朝向组按 25° 圆周角差判重，查询时针对两辆候选车分别按预测角差选图，再由 Reader 判定身份。

| 方法 | 写入 | 查询 |
| --- | --- | --- |
| `grid_write_grid_read` | 4×4 去重，满仓拒收新方向 | 4×4 硬路由 |
| `heading_refuse` | 预测朝向判重，满仓拒收新方向 | 预测朝向 |
| `heading_keep_older` | 预测朝向判重，最近的一对保留较早原型 | 预测朝向 |
| `heading_keep_spread` | 预测朝向判重，移除最近的一对中更靠近剩余原型的一份 | 预测朝向 |
| `unlimited_heading` | 全存 | 预测朝向 |
| `pose_replace_pose_read` | 真实位姿判重，最近的一对保留较早原型 | 真实位姿 |
| `pose_keep_spread` | 真实位姿判重，移除最近的一对中更靠近剩余原型的一份 | 真实位姿 |

两种腾位都把新原型和四份旧原型一起比较。如果选中要移除的是新原型，本次记为拒收。真实方位还用于统计每道题的两辆候选车能否各找一份 25° 以内的近图。

结果写到 `out/experiment8_heading_replay_*`。`report.md` 包含四方向身份结果、晚到车尾和末步方向覆盖，并列出两种腾位规则判定不同的末步题。`writes.json` 记录每步写入后的图库及近图覆盖变化。`questions.json` 保存每道题的选图、路由所用角差、真实角差和 Reader 原始分。`headings.json` 记录这次用朝向头重新计算的预测角。

#### 三条留出的 CARLA 往返路线

```bash
python -u run_experiment8_multiscene_heading.py \
  --heading out/experiment8_view_heading_mj9xvonn/last.pt
```

主评使用实验七的 `foreground/replay_prepost-s7/last.pt`。默认按归档目录名从新到旧检查 `out/foreground_memory_*/foreground`。可用 `--experiment7 <运行目录>/foreground` 指定。入口核对完整训练记录、数据和计划摘要、8 条训练与 3 条留出路线、裁图模式和权重元数据。若保存的计划副本字节与源文件不同，入口可用原计划校验摘要并核对两份内容。可用 `--experiment7-plan <原计划文件>` 指定原计划。找不到已核验的权重时会报错。

在 `scene_04_00`、`scene_05_00` 和 `scene_05_01`，实验七主权重与实验八第 100 轮共享同一批冻结特征、预测朝向和路线外独立查询。所有组合沿同一时间轴在写入后查询；重复返回同一张图时保留这一查询步。每套权重对比四格保留较早、四格删夹心、递归 8 槽和全存。每种方法分别允许所有合格裁图写入，或跳过被标记为触边的单车裁图。全部组合沿用冻结的模型，无需重新训练或采集。

结果写入 `out/experiment8_multiscene_heading_*`。`report.md` 分未截边写入、截边写入和未截边查询报朝向误差。近图覆盖用真实角差 ≤25° 统计，区分曾放行写入、当前图库里有近图，以及实际读到近图。递归组只报告曾放行的历史近图，因为没有可单独索引的原型。逐图朝向见 `headings.json`，每条路线的身份分数与腾位分别保存在各场景子目录。
