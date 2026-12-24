[← 上一篇：05 · 材质、VGUI 与粒子](./05-materials-vgui-particles.md) | [返回主指南](../SKILL.md)

# 06 · 1 转 8 零重叠分包、比尔尸体、方案 A2 序列对齐、原子门禁与实机 QA

本手册覆盖 **1 转 8 套件装配（`scripts/pack8/s1_..s3_`）**、**比尔牺牲静态尸体（`namvet_deathpose.mdl`）标准构建与换姿排雷**、**方案 A2 动画序列与群服跳舞包零偏移规范**，以及 **离线视觉终审与实机 QA 排雷**。

**本章目录**：[1. Zoey 骨架复用路线](#1-为什么全-8-人必须走-zoey-骨架复用路线) · [2. 方案 A2 动画序列与 616 跳舞包对齐](#2-现行标准方案-a2-动画序列与群服跳舞包-616616-零偏移对齐) · [3. 比尔牺牲静态尸体模型](#3-比尔牺牲静态尸体模型namvet_deathposemdl标准构建与换姿指南) · [4. 1 转 8 装配、原子门禁与封包](#4-1-转-8-装配原子门禁与安全封包scriptspack8s1_s3_) · [5. 离线视觉终审与实机 QA](#5-离线视觉终审s3_render_vpk_qapy与实机-qa)

---

## 1. 为什么全 8 人必须走 Zoey 骨架复用路线

直接移植每位角色原生骨架需重算 8 套四肢/手指/碰撞体、重拟合 8 套裙摆 VRD 且极易突破 128 骨上限。

**定型架构**：全 8 位生还者 3P 与 2 份过场 `_light` 模型共享同一套经单人实机定型的 **Zoey 骨架 3P 源**，1P 共享同一套 **标准 Z-up 原生 59 骨手模**（+ 可选 1P 物理骨），并由 Bill 侧附加 1 份 **比尔牺牲静态尸体模型（`namvet_deathpose.mdl`）**；1 转 8 仅做 **「同步源 + 材质隔离 + 8 套方案 A2 序列 + `_light` 归一化 + 比尔尸体定点注入 + 封包验收」**，**严禁重跑 `p1_build_3p.py` / `p5_build_1p_arms.py`**。

**手模权重沿用单人母版。** 冻结时保存母版的左右腕验收记录。分包和整合包按骨名核对成品权重，采用标准腕部防反撬权重的母版按 [04 手册 §6.4](./04-1p-view-arms.md) 复查同一组切片。装配期间不重新计算腕部权重。仅扩包的历史母版保持原有手模。

---

## 2. 现行标准：方案 A2 动画序列与群服跳舞包 616/616 零偏移对齐

> [!WARNING]
> **已彻底废除旧方案**：严禁再使用旧版 44 对本地 `zoey_clones` 实体克隆（实机存在缺 TLS 末尾 12 槽、推僵尸旧 Activity、**霰弹装弹跳帧**、autolayer 越界，以及 `studiomdl` 长分段 `sectionframes=30` 同路径 `.smd` 去重偏移错乱导致人物僵直畸变 Bug）。

### 2.1 统一复用 `dev/shared/` 公共底座

- **角色契约**：直接 `import` [config_8in1.py](../../../../dev/shared/lib/config_8in1.py) 的 `SURVIVORS`、`NEKOMDL`、`VPK_EXE`、`OfficialVpkLoader`、`inspect_mdl_bytes`。
- **序列母脚本与 Gate 8**：[build_sequence_qci.py](../../../../dev/shared/lib/build_sequence_qci.py)（含 `parse_mdl_vm_fast`、`DancePackVfs`、`verify_dance_pack_gate8`）。
- **现成最新 QCI 与 `_light` 动画源**：直接同步 `dev/shared/sequences/` 下 8 份方案 A2 `animation_{zoey,bill,francis,louis,rochelle,nick,coach,ellis}.qci` + 2 份 `animation_{teenangst,biker}_light.qci` 及 `anims/`、`teenangst_light_anims/`、`biker_light_anims/`。

### 2.2 方案 A2 五大铁律

1. **5 层最新官方 VPK 对齐**：按 `update > dlc3 > dlc2 > dlc1 > base` 提取官方槽位（Zoey 含 TLS 末尾 12 条 Fidget 共 `947` 官方槽）。
2. **零本地克隆、零重名、零坏 Autolayer（防联机随机变体 T-Pose）**：每角色仅保留 4 条本地实体序列（根序列、`ragdoll`、`reference (0x400)`、`proportions (0x41C)`）。引擎 `virtualmodel_t::AppendSequences` 仅对同名 `$declaresequence` 的**第一个**槽位清除 `STUDIO_OVERRIDE (0x800)`，重名会导致第 2 个槽位在单人测不出、进联机服务器命中随机变体索引时瞬间变 T 字；且 `build_sequence_qci.py` 必须保留 `allow_steal` 外层防抢槽机制（防误抢后方精确槽位）与剔除教程错配的 4 条 `coach_AimMatrix_*_layer`。
3. **Zoey 池优先 + 女池纯洁性 + 第三方动作包兼容**：先穷尽 Zoey 池（`anim_teenangst / gestures_TeenAngst`，`84.3%–99.8%`）再回退 Rochelle 池（`anim_producer / gestures_producer`），兼容 **`zoey_slot_020`（护裙）与 `zoey_slot_031`（蹲姿）** 等第三方动作槽位。**L4D2 四人严格 `0` 男骨**；L4D1 三男仅链尾挂 `anim_NamVet.mdl`（`<= 85` 条，仅兜底《短暂时刻》过场与发呆，**严禁 `anim_Biker.mdl`**）。
4. **末尾无害空壳占位精确对齐 616 支舞**：在官方 `0..N-1` 之后、`reference`/`proportions` 之前追加唯一名空壳 `$declaresequence "__dance_pad_xxx"`（纯 `0x0800`，无 `ACT_*`、无 autolayer，纯原版服 0 感知），根治常见群服多动作扩展包（616 条舞蹈序列槽位）虚拟模型偏移误播舞蹈。
5. **Gate 8 实编译 `.mdl` 虚拟模型硬校验**：直接调用 [build_sequence_qci.py](../../../../dev/shared/lib/build_sequence_qci.py) 中的 `verify_dance_pack_gate8()` 对实编译 `.mdl` 模拟虚拟模型挂载，硬断言全 8 人 `DanceMoves_1..265`（`616/616`）**偏移 `== 0` 且日常 `ACT_*` 撞车 `== 0`**。

> [!NOTE]
> **若特殊场景需从 `.mdl/.ani` 解码自定义本地动作 SMD（防踩雷备忘）**：L4D2 `mstudio_frame_anim_t` 头为 **24 字节**（`Quat48` 在前、`Vector48` 在后）；根骨 `Pelvis` 编译会加 `R_z(+90°)`，解码重编前须做 `R_z(-90°)` 逆旋转；多个长分段序列（`sectionframes=30`）严禁指向同一个 `.smd` 路径，须用不同文件名副本。

### 2.3 全 8 人方案 A2 锁定基准表

| 角色 | 官方槽 `N` | 末尾占位 `pad` | 编译后总局部序列 `N+pad+2` | `ragdoll` 索引 | 过场 `_light` (11 槽) | Gate 8 舞蹈区（616 条） |
| :--- | :---: | :---: | :---: | :---: | :--- | :---: |
| `zoey`（佐伊） | `947` | `0` | **`949`** | `1` | `survivor_teenangst_light` | `1071 .. 1686` |
| `rochelle`（罗谢尔） | `930` | `7` | **`939`** | `1` | — | `1131 .. 1746` |
| `bill`（比尔） | `1013` | `75` | **`1090`** | `1` | `namvet_deathpose`（静态尸体） | `1267 .. 1882` |
| `coach`（教练） | `912` | `98` | **`1012`** | `1` | — | `1239 .. 1854` |
| `ellis`（埃利斯） | `927` | `144` | **`1073`** | `1` | — | `1278 .. 1893` |
| `francis`（弗朗西斯） | `1016` | `149` | **`1167`** | **`13`** | `survivor_biker_light` | `1344 .. 1959` |
| `louis`（路易斯） | `1013` | `149` | **`1164`** | **`10`** | — | `1341 .. 1956` |
| `nick`（尼克） | `923` | `152` | **`1077`** | `1` | — | `1275 .. 1890` |

---

## 3. 比尔牺牲静态尸体模型（`namvet_deathpose.mdl`）标准构建与换姿指南

《短暂时刻（The Passing）》及模型测试图中用于展示比尔牺牲状态的静态尸体为独立模型 **`models/survivors/namvet/namvet_deathpose.mdl`**，不随 `survivor_namvet.mdl` 自动替换；1 转 8 套件中应将其纳入标准交付，**统一直接复用跨角色公共库 [bill_deathpose_kit.py](../../../../dev/shared/lib/bill_deathpose_kit.py)**（由各角色工程在 `scripts/single/p5b_build_bill_deathpose.py` 薄封装并按当前模型实测参数调用）。

### 3.1 官方二进制规格与空间坐标契约（实测自 `left4dead2_dlc1`）

- **交付路径与组件**：`models/survivors/namvet/namvet_deathpose.{mdl,vvd,dx90.vtx}`，**无 `.phy`**（严禁生成或打入碰撞体）。
- **骨架与序列**：`$staticprop`（编译后 `flags & 0x10 == 0x10`），仅 `1` 根静态骨 `static_prop`，单序列 `ref`；直接复用同包 3P `$cdmaterials`（**0 字节新增贴图**）。
- **坐标系与地图贴合**：
  - 最终编译态 MDL 空间为 **面向 `+X`、左侧 `+Y`、上方 `+Z`**；
  - 后背紧贴 `x = 0` 平面（《短暂时刻》发电机侧壁），坐面贴 `z = 0` 平面；
  - 官方比尔 VVD 包络参考：`min = [-0.24, -14.76, -0.99]`，`max = [49.73, 15.31, 28.46]`；
  - **步枪为地图独立实体**：地图中比尔怀中/两腿间的 M16 步枪并非尸体模型网格的一部分，摆姿时两腿之间与胸腹前应预留合理空档（约 `x ∈ [15, 28], y ∈ [-5, +5]`），避免与地图步枪严重穿插。

### 3.2 NekoMDL 2.3.0 `$staticprop` 旋转补偿与高面数分块铁律

1. **必做 $R_z(-90^\circ)$ 逆旋转补偿**：实测 NekoMDL 2.3.0 编译 `$staticprop` 时会对输入 SMD 的顶点与法线施加 **$R_z(+90^\circ)$**：$(x, y, z) \mapsto (-y, x, z)$。因此应在目标 MDL 空间（`+X` 朝前）直观完成摆姿与接地，**写出静态 SMD 前施加逆旋转 $R_z(-90^\circ)$**：$(x, y, z) \mapsto (y, -x, z)$，编译后顶点与法线严格 1:1 落回目标空间。
2. **多 `$body` 分块防 16-bit 顶数溢出**：高面数 3P 网格（如 `> 65,535` 顶）严禁合并成单一静态 SMD，必须沿用 3P 原分块拆写为多份 `$body "<bp>" "../shared/deathpose/dp_<bp>.smd"`（半透明玻璃置末尾，QC 保留 `$mostlyopaque` 与 `$ambientboost`），避开 Source 1 单 StripGroup `65,535` 顶上限。

### 3.3 公共库之上必做的「逐模分析与定制」四步检查（严禁机械硬套默认参数）

> [!IMPORTANT]
> **核心定位**：`bill_deathpose_kit.py` 保证跨角色**零骨长拉伸、零错轴撕裂、零编译/封包坑**，但**不是一键免审图的万能黑盒**；默认 `get_default_sitting_pose()` 仅提供基于标准 0° T-Pose 的起手初稿，每个新角色生成尸体前必须实测分析以下 4 项并在薄封装 `single/p5b_build_bill_deathpose.py` 中按模定制：

1. **先查源模静止姿态（T-Pose vs A-Pose 臂角 + 辅助骨存在性）**：
   - 先读本角色 `proportions.smd` 实测 `UpperArm -> Forearm` 真实静止方向与腿角；默认预设按 `0°` 水平 T-Pose 标定，若本角色为 `custom_apose` 或 `zoey_apose`（原生垂臂 `30°~72°`），**必须扣除静止垂臂角后再算 `UpperArm` 目标旋转**，严禁直接叠加默认上臂角导致双臂过旋穿胸拧肩；
   - 核对本角色是否具备 `L/R_Ulna`、`L/R_Wrist`（缺失时须减小前臂旋前角防腕口拧紧）及真实足部 Helper 骨名（如 `<prefix>_foot_l/r`）。
2. **再核体型比例（臀/脚齐平 + 手/大腿实时净空）**：
   - 按本角色 `proportions.smd` 的真实大腿/小腿骨长实算并微调 `L/R_Calf` 屈膝角，使臀底与双鞋跟处于同一水平坐面（避免长腿顶空臀部或短腿脚悬空）；
   - 按本角色臂长与大腿粗细，拿真实蒙皮后的腿部网格表面高度核算手腕与指尖净空（确保掌心高于大腿表面 `+0.6"~1.2"`，既不悬空飘浮也不扎进腿肉）。
3. **三查服饰、长发与二级骨结构（因衣制宜）**：
   - **裤装 / 紧身衣**：无需裙骨微调，可关闭或缩窄 `soft_floor_bp_names`；
   - **短裙 / 长礼服 / 和服宽袖**：按本角色实际裙骨/袖骨名在 `extra_bone_rots` 中逐链调姿，贴盖大腿弧度防顶穿走光，挂在 `skirt_*_root` 下的垂带/飘带切勿重复叠加大幅度外展角；
   - **长后发 / 双马尾 / 翅膀 / 兽尾 / 高帽**：长后发与厚后裙必须适度前拨或侧绕，防止被 `x_min = +0.15"` 把整个人顶离背墙悬空；横向饰品与尾部尽量收拢在官方比尔宽度包络（`y ∈ [-16, +16]`）内。
4. **四核面部 VTA 帧号与幅度 + 姿态创作方式选型**：
   - 先实测本角色 `bp_face.vta` 的闭眼/微笑帧索引与眼睑闭合深度，防眼皮穿插或表情僵硬；
   - **简单标准坐姿**走参数化 FK（`get_default_sitting_pose` + 逐模微调）；**复杂艺术姿势**（侧躺、托腮、抱膝、扶墙、倚枪、手雕裙褶等）优先在 Blender 可视化摆姿或导入 MMD `.vpd`/`.vmd` 姿态帧修穿模后，走 `custom_delta_w` 接入公共库底座，切勿用纯欧拉角硬凑。

### 3.4 摆姿与防畸变四大血泪铁律（手工 FK / 后续换姿势通用）

1. **【头号红线】必须读取真实 `proportions.smd` 绑定骨架，严禁误用 `ref.smd`！**
   - 全部 3P 网格 `bp_*.smd` 均 `0.000000"` 绑定在角色自身 `source/shared/proportions.smd` 骨架上，而 `ref.smd` 为官方 Zoey 原版骨架，其肩/肘/腕/指关节枢纽相对角色真实网格偏移高达 **`2.8"~4.8"`**；
   - 一旦误用 `ref.smd` 做 FK 摆姿，指节会绕远在 4″ 悬空处的假枢纽旋转，手指瞬间撕裂成锯齿阶梯状僵尸爪，肘部与膝部全部折瘪凹陷！
2. **【手臂/手指解剖学与 VRD 铁律】**：
   - **肘部 (`L/R_Forearm`) 严格纯单轴铰链屈曲**（仅绕肘折轴单自由度旋转，`0°` 轴向扭转、`0°` 侧掰），严禁在肘部硬加旋前角，否则大臂/泡泡袖在肘窝拧成麻花；
   - **前臂旋前 (`pronation`) 必须模拟 VRD 平滑分担**：`Ulna` 分配 `50%`、`Wrist` 与 `Hand` 分配 `100%`（因袖子/袖口大量权重绑定在 `Ulna` 与 `Wrist` 上）；
   - **双手贴腿防穿肉**：搭放于大腿或身体表面时，须拿真实蒙皮后的腿部/躯干网格计算高度包络，让手掌高出表面 `+0.6"~1.2"`、五指沿真实指节枢纽向掌心柔和微曲，杜绝指尖扎进大腿肉里；
   - **面部表情烘焙**：直接从 `bp_face.vta` 解析叠加目标表情帧增量（如闭眼 `upper_left/right_lowerer=1.0` + 温柔微笑 `smile=0.28`）。
3. **【精准接地、贴墙与裙摆/饰带控制】**：
   - **以真实人体网格（`skin_tights` 的臀底与鞋跟）定 `z_min = +0.05"` 落地**，切勿以全网格最低点（易被后裙或下垂饰带垫高导致整体浮空）；
   - 对低于台面 `z < 0.45"` 的柔软裙摆/饰带/尾部施加单调光滑 $C^1$ 台面软托平 $z' = 0.05 + 0.40 \exp\big((z - 0.45)/0.40\big)$，模拟布料自然铺展台面、保法线不反转且零穿台；
   - 以全网格 `x_min = +0.15"` 贴近 `x = 0` 背墙，零穿墙；注意挂在 `skirt_*_root` 等父骨下的垂带/飘带切勿重复叠加大幅度外展角，前裙应顺大腿弧度贴盖严密防走光。
4. **【强制 10 英寸手臂/手指微距终审】**：
   - 仅看全身 6 宫格（含 `x=0` 半透明背墙与官方比尔青色幽灵叠合）极易漏掉手指撕裂与手掌穿腿——**必须追加 4 张 10 英寸左右臂/肘部/双手微距特写**（如 `qa/p5b_deathpose_hands_qa.png`）并通过图像查看工具逐根手指、逐寸袖口肉眼验收通过后才允许进入 1 转 8 打包。

### 3.5 后续换姿势扩展路径（直接复用公共库，无需重推管线）

当需要为比尔尸体更换全新姿势（如躺卧、侧靠、抱膝、扶墙、托腮等）时，仅需替换「姿态输入」一环，公共库 `bill_deathpose_kit` 的 $R_z(-90^\circ)$ 补偿、接地、软托平、编译、门禁、自动对焦手部微距渲染与 1 转 8 注入全自动复用：

- **方式 A（参数化 FK 调姿）**：基于 `dpkit.get_default_sitting_pose(...)` 覆盖目标 `joint_rot`（手臂统一调用 `dpkit.make_vrded_arm_rot(...)` 强制锁死纯单轴屈肘 + `Ulna 50% / Wrist 100%` 旋前）与 `vta_frame_weights`。
- **方式 B（Blender / 外部动画帧烘焙姿势）**：在 Blender 导入基于真实 `proportions.smd` 的 128 骨骨架进行可视化手动摆姿，或套用任意 VMD/FBX/Source 动作帧，将每骨的 MDL 空间蒙皮增量矩阵字典直接传入 **`dpkit.build_deathpose_smds(..., custom_delta_w=...)`**（自动完成真实人体接地 `z>=0.05"`、背贴 `x>=0.15"`、柔软布料 $C^1$ 托平与 $R_z(-90^\circ)$ 多 `$body` 静态 SMD 导出），随后一键运行 `dpkit.render_deathpose_qa_suite(...)` 终审并跑 `pack8/s1..s3` 即可。

### 3.6 1 转 8 严格分包隔离铁律（严禁污染其他角色分包）

- **仅打入含比尔的两份 VPK**：
  - `独立分包/<角色名>_Bill_<版本号>.vpk`（`$cdmaterials "models/survivors/<prefix>_bill/"`）
  - `整合包/<角色名>_全8人完整版_<版本号>.vpk`（`$cdmaterials "models/survivors/<prefix>_all/"`）
- **其余 7 个独立分包（Zoey / Francis / Louis / Rochelle / Nick / Coach / Ellis）严格不含**：`s1` 仅在 `spec.key == "bill"` 时编译写入，`s2` 对其余 7 个独立分包硬断言不含任何 `namvet_deathpose` 条目，确保 Gate 10 28 对独立分包保持 `overlaps == 0`。

---

## 4. 1 转 8 装配、原子门禁与安全封包（`scripts/pack8/s1_..s3_`）

### 4.1 `s1_build_and_pack.py` 装配要点

1. **骨名子集门禁、T-Pose 8 角色布娃娃补丁 & `_light` 归一化**：
   - 校验全部引用动画 SMD 的骨名均属本模型 `DefineBones.qci` 子集；
   - 若母版为 `tpose` / `custom_apose`，对复制到本地 `source/qc/` 的全部 8 份角色 `animation_*.qci` 统一调用 `rig_pose_kit.patch_ragdoll_upperarm_constraints()`（详见 [01-3p-skeleton-mesh-face.md](./01-3p-skeleton-mesh-face.md) 第 2.3 节第 4 条，严禁改动只读 `dev/shared/sequences/`）；2 份 `_light` QCI 无 `$collisionjoints` 且自带 `proportions`，零改动兼容；
   - `teenangst_light_anims/dlc1_intro_zoey_idle.smd` 与 `biker_light_anims/dlc1_intro_male_idle.smd` 须按本角色 `ref.smd` 骨长归一化，防《短暂时刻》大桥过场拉扯。
2. **双套材质命名空间（38 次 NekoMDL 2.3.0 编译 → 9 份 VPK）**：
   - **8 份独立分包**（19 模型：8×3P + 8×1P + 2×`_light` + **1×Bill `namvet_deathpose`**）：每角色独立 `stage` 防覆盖；`$cdmaterials` 与全部 `.vmt` 重定向至 `models/survivors/<prefix>_<role>/` 与 `models/weapons/arms/<prefix>_<role>/`，断言 **0 旧路径残留**；比尔尸体仅编入 `bill` 分包，其余 7 分包严禁编入；
   - **1 份全 8 人整合包**（19 模型：含 1×`namvet_deathpose`）：共享 `<prefix>_all/`，大贴图仅存 1 份；
   - 打包前清理任何 `.dx80.vtx/.sw.vtx`，严禁残留 `hidden/` 或 `$no_draw` VMT。
3. **中文 VPK 封包与文件名长度硬红线**：
   - L4D2 附加组件文件名存在 **`char[64]`（最多 63 GBK 字节）上限**，实测 `65` GBK 字节会被截断导致无法挂载；交付 `.vpk` 文件名严格 **`<= 60` GBK 字节**（推荐 `<角色短名>_<Survivor>_<版本号>.vpk`）；
   - `addoninfo.txt`（单人版与 1 转 8 通用）用 **UTF-8 无 BOM**；**省略 `addontagline`**（L4D2 菜单不显示），**固定 `addonContent_Survivor 1`**（菜单右侧显示「生还者模型」），**`addonauthor` 填写当前执行制作的 AI 模型名称**（非固定值，随实际使用的 AI 模型填写）；**`addontitle` 只写 `<角色名>替换<生还者名>`**（整合包写 `<角色名>替换全8人`），**`addonDescription` 只写 `<角色名>替换<生还者名>`（可按需附加版权说明）**，**严禁写入版本号、骨数/序列/材质等技术参数、互斥说明等其他无关内容**（此类说明仅写在外置 `使用说明.txt` 中，并写明“整合包与分包互斥，请二选一”）。标准模板：
     ```text
     "AddonInfo"
     {
     	addonSteamAppID		550
     	addontitle		"<角色名>替换<目标>"
     	addonversion		"<版本号>"
     	addonauthor		"<当前执行制作的 AI 模型名称>"
     	addonDescription	"<角色名>替换<目标>（可按需附加版权说明）"
     	addonContent_Survivor	1
     }
     ```
   - 先在**纯 ASCII 临时目录**运行 `vpk.exe <dir>`，完成后再 `shutil.move` 重命名为中文 `.vpk`；解析 `vpk.exe l` 时跳过 `startswith("cdynamicfunction:")` 噪声行。

### 4.2 `s2_verify_and_publish.py` 通用原子门禁复用与标准发布布局

直接组合调用公共库 [verify_8in1.py](../../../../dev/shared/lib/verify_8in1.py) 与 [pack_pipeline_kit.py](../../../../dev/shared/lib/pack_pipeline_kit.py) 的跨角色通用原子原语（**禁用底部老 `verify_vpk()`**；单人 P7 打包/解包/只读保护可直接复用 `pack_pipeline_kit` 的 `build_addoninfo_text`、`pack_vpk_ascii_safe`、`extract_and_verify_vpk_crc`、`verify_readonly_sources_and_game_addons`）：

- `verify_vpk_integrity(vpk_path, max_gbk_name_bytes=60, allow_pcf=...)`（Gate 1：GBK 长度 + 全条目 CRC32 + 零旧 VTX/PCF）
- `verify_addon_metadata(payloads)`（Gate 2：UTF-8 无 BOM + `256×256` Baseline RGB `SOF0`）
- `verify_vvd_bytes(vvd_bytes, mdl_checksum)`（Gate 3/7/8：`<= 3` 权重 + `coincident_diff_w == 0`）
- `rig_pose_kit.diagnose_melee_weapon_grip(mdl_b, vvd_b)` + `31` 挂点校验（Gate 3：全 8 角色 3P 均须断言 `len(mdl.attachments) == 31`、含 `weapon_bone`/`L_weapon_bone`、全 15 种官方近战 + 步枪/手枪 `pass == True` 且 `pocket_err_R/L <= 0.15"`）
- `build_sequence_qci.verify_dance_pack_gate8(...)`（Gate 4：全 8 人 `616/616` 零偏移零撞车）
- `verify_vgui_entries(payloads, surv_keys, expect_square_size=512)` + `verify_materials_reachable(...)`（Gate 9）
- `verify_split_isolation(split_vpks_by_role, shared_whitelist=...)`（Gate 10：28 对独立分包两两交集 `== []`）
- **比尔尸体专项门禁（直接调用 `bill_deathpose_kit.verify_deathpose_mdl`，Gate 7）**：对含 `bill` 的 VPK（Bill 独立分包与全 8 人整合包）硬校验 `namvet_deathpose.{mdl,vvd,dx90.vtx}` 存在且无 `.phy`、`1` 骨 `static_prop`、`flags & 0x10 == 0x10`、单序列 `ref`、总面数与 3P 一致、`diff_w == 0`、`$cdmaterials` 精确指向同包隔离命名空间、`bbox_min[0] >= 0.0` 且 `bbox_min[2] >= 0.0`；对不含 `bill` 的其余 7 独立分包硬断言 **0 条 `namvet_deathpose` 残留**。

全部 10 道门禁 PASS 后发布至 **`build/<角色名>/<版本号>/`**（不带 `v` 前缀，生还者位名首字母大写英文，永不覆写旧版本号）：
- **试作 / 实机调试版本**：未定型前的单人试玩与精修迭代统一仅用 **`beta<数字>`**（如 `beta1`、`beta2`、`beta3`，不加数字版本号前缀），绝不提前占用正式版本号；
- **正式版**：定型后的首个正式发布（尤其是 1 转 8 完整版）统一从 **`1.0.0`** 开始，后续正式更新再顺延 `1.0.1` / `1.1.0`。

```text
build/<角色名>/<版本号>/
  整合包/<角色名>_全8人完整版_<版本号>.vpk
  独立分包/<角色名>_{Zoey,Bill,Francis,Louis,Rochelle,Nick,Coach,Ellis}_<版本号>.vpk
  立绘与说明/{HUD头像_512.png, 大厅头像_512.png, 倒地立绘_512x256.png, 成品校验清单.json, 使用说明.txt}
```

> [!NOTE]
> 试作单人版放 `build/<角色名>/<版本号>/<角色名>_<Survivor>_<版本号>.vpk`（如 `build/<角色名>/beta1/<角色名>_Zoey_beta1.vpk`）；1 转 8 正式发布版（如 `1.0.0`）不得在版本根目录残留单人 VPK 或重复立绘/JSON。

---

## 5. 离线视觉终审（`s3_render_vpk_qa.py`）与实机 QA

### 5.1 离线编译态视觉终审

- **必须直接从发布态成品 VPK 解包**（直接复用独立零旧工程依赖的公共渲染底座 [qa_render_kit.py](../../../../dev/shared/lib/qa_render_kit.py) 读取真实 `.mdl + .vvd + .vtx + .vmt + .vtf`）在 Blender 5.x 渲染 9/16 宫格验收图，必检项包括：
  - 全角色 3P 站姿、Zoey/Francis `_light`、站/跑/6 蹲姿（含横蹲走）、红皮白裤穿模检查；
  - **双态挂点与全近战握持核查**：挂身态 `w_eq_painpills` / `w_eq_molotov` / `w_eq_pipebomb` / `w_eq_medkit` 贴合腰背不悬肋不埋外套背包；手持态覆盖 `L_weapon_bone` 棒球棍/消防斧与 `weapon_bone` 平底锅/武士刀/步枪/3~5 槽道具紧贴掌心不悬空；
  - 手部测试动作伸掌/握拳、91° FOV 多武器与冻结锁骨第三方武器；
  - 从成品 **Bill 独立分包（`<prefix>_bill`）与全 8 人整合包（`<prefix>_all`）** 解包 `namvet_deathpose.mdl` 渲染 4 宫格专项对照图（正面、**10 英寸双手微距**、右侧靠墙、面部特写），验证两套隔离命名空间贴图 100% 正常无紫黑。
- **T-Pose 动画回放铁律**：离线回放任何动画必须调用 `foot_ik_kit.ModRigSim.eval_pose_full()`（自动叠加 `a_proportions` + `Studio_SolveIK` + 二进制 VRD `NO_ALIGN`），严禁把裸 `anim_teenangst` 局部旋转直接套在 T-Pose 骨上；红皮白裤着色按材质基名精确匹配防前缀子串误命中。
- **必须通过图像查看工具亲眼核验生成的 PNG**，严禁只看退出码 0 就声称通过。

### 5.2 实机测试防破坏红线与控制台验收速查

1. **`addonlist.txt` 编码与进程锁定红线**：真实游戏目录 `left4dead2\addonlist.txt` 为 **`gbk` / `gb18030` 无 BOM + LF 换行**。严禁用 UTF-8 文本工具覆写（L4D2 以 GBK 读取 UTF-8 中文会全变乱码并自动启用全部禁用 Mod）；修改前必须确认 `left4dead2.exe` 已退出、完整备份原字节，并用 Python 显式 `gbk` 读写校验。
2. **隔离沙盒暗雷**：`-basedir <sandbox> -steam` 会触发 Steam 把全部创意工坊 Mod 重下数 GB 到沙盒，且 Steam 以 `RUNASADMIN` 运行时易崩 `0xC0000005`；无必要不另建隔离目录。
3. **`!c` 换肤盲区**：在 L4D2 地图用 `!c` 换装为 Zoey **只换 3P 与 HUD，1P 手模仍是原槽位角色**；测 Zoey/L4D1 1P 手模须进对应战役图（如 `c7m1_docks`），测 L4D2 四人进 `c2m1_highway`。
4. **实机脚本时序与视角陷阱**：`listenserver.cfg` 早于客户端连入触发，须等 `Redownloading all lightmaps` 及开场 15~18s 过场结束；单机模式跳过 `wait`，连发 `jpeg` 会覆盖，须外部发键或 GDI `BitBlt` 抓窗；`thirdperson_mayamode 1` 会死锁镜头朝向，转体拍侧面须解锁。
5. **实机控制台快速验收命令集**（进入本地房间后在控制台输入）：
   ```text
   // 1) 切图（L4D1 槽位测 Zoey/Bill/Francis/Louis；L4D2 槽位测光影闪面）
   map c7m1_docks              // 或 map c2m1_highway（开场蓝色 22 号赛车旁绿色营灯最易测闪面）
   sv_cheats 1; god 1; sb_stop 1

   // 2) 3P 多角度（站姿/走路/蹲走/手电筒/倒地/全近战手持与 3~5 槽挂点）
   thirdpersonshoulder         // 或 thirdperson + thirdperson_mayamode 0 环绕检视
   give baseball_bat; give fireaxe; give frying_pan; give katana; give rifle; give pistol   // 检 L_weapon_bone 与 weapon_bone 两大近战族及枪械掌心握持
   give bile_bomb; give molotov; give pipe_bomb; give first_aid_kit; give defibrillator; give pain_pills; give adrenaline   // 检 3/4/5 槽手持握位与收起挂身贴合
   // 倒地腿部与 incapped VGUI 检验：关闭 god 后自伤倒地，或第三方倒地测试指令

   // 3) 1P 91° FOV 断臂与遮挡柱检验
   firstperson
   cl_viewmodelfovsurvivor 91
   give frying_pan; give pumpshotgun; give autoshotgun; give rifle_m60; give katana; give pistol

   // 4) 面部表情与口型闭合排查（分离背景 LOOP 情绪与 VTA 默认帧）
   survivor_expressions 0          // 临时关闭 exp_idle / exp_angry / exp_fear 背景循环（默认 1）
   survivor_expressions_anger 0.2  // 强制触发轻度战斗表情（复原填 -1）；同理 survivor_expressions_fear
   flex_rules 0                    // 临时关闭全部 flex 规则回归 frame 0 默认闭嘴脸（默认 1）
   ```
