[← 返回主指南](../SKILL.md) | 下一篇：[02 · 站姿扶正与躯干权重 →](./02-spine-align-and-torso-weights.md)

# 01 · 3P 源资产解包、128 骨骨架、QC 标准头、分块与面部/内裤防穿模

本手册覆盖 **P0 → P2**（资产解析、3P 骨骼嫁接、QC 标准头、零减面分块、面部 VTA、贴身衣与内裤防穿模）。P1 标配的站姿扶正、两段直立脊柱与躯干权重选型详见 [02-spine-align-and-torso-weights.md](./02-spine-align-and-torso-weights.md)。

**本章目录**：[1. 源资产解析与暗雷](#1-源资产解析规范与开局必排暗雷) · [2. 骨架嫁接与 128 骨预算](#2-a-pose--t-pose-三轨并行骨架嫁接规范与-128-骨预算) · [3. QC 标准头与 31 挂点/武器骨](#3-3p-qc-标准必填指令头与挂点校准) · [4. 零减面分块与共点权重](#4-零减面-bodypart-分块与共点权重门禁) · [5. 面部 VTA 与口腔防穿洞](#5-面部表情59-官控--mouth-0--22-帧-vta与口腔防穿洞) · [6. 贴身衣与内裤防穿模](#6-贴身衣双层紧身衣与内裤-8-姿态零穿模算法)

---

## 1. 源资产解析规范与开局必排暗雷

### 1.1 按源格式选提取方式

- **PMX（首选纯 Python 二进制直读）**：在工程脚本 `scripts/single/p0_setup_assets.py` 中直接用 Python 解析 PMX 落盘为 `references/orig_src/*_meta.json` + `*.npz`。**避免经 `mmd_tools` 中转**，否则会引入 `mmd_edge_scale` / `mmd_vertex_order` 记账顶点组污染 3 权重截断。
- **CS2 `.vmdl_c`**：用 `Source2Viewer-CLI` 反编译到 `references/orig_dump/`。
  - **排雷 1**：`Source2Viewer-CLI` 会向上查找 `gameinfo.gi` 递归解出无关 CS2 公共 `animation/phase2/characters/`，解包后须立即审计并清理只留目标部件 DMX 与 PNG。
  - **排雷 2**：CS2 DMX 的 UV 原点在左上（Top-Down），写入 SMD 必须做 `1.0 - v` 翻转。
  - **排雷 3**：先实测 `*_m` 蒙皮骨朝向！若模型已天然面向 `-Y`、左 `+X`、上 `+Z`，严禁照抄旧脚本再乘 `-90°Z`；仅当实测面向 `+X` 时才施加 `-90°Z`。
  - **排雷 4（三脊柱重合）**：CS2 源骨常把 `spine_1_m / spine_2_m / spine_3_m` 堆叠在同一世界坐标，须沿 `spine_0_m → neck_0_m` 按 `0.28 / 0.52 / 0.78` 非零插值展开（并结合 02 手册确认直立两段式映射）。
- **FBX**：用 Blender 5.x 后台脚本一次性提取网格、Loop 法线、UV、8 槽权重、骨架与全部 Shape Keys 序列化为 `meta.json + data.npz`（放在工程 `scripts/single/p0_extract_fbx_blender.py`），下游纯 Python 完全解耦；交互检查贴图通道、翻转法线与共面叠面可结合 Blender MCP（若当前环境已配置）或 Blender CLI 离线脚本完成。

### 1.2 开局必排 6 大源资产暗雷

1. **隐藏叠面与 AL 发光叠壳**：检查头颅内部隐藏表情面（`メガネ / 镜片 / 涙 / 照れ / HL / Face_Dehe / Face_Sweat`）以及 100% 共面 AL 自发光叠壳（`*AL` 材质），导出前必须剔除（AL 金纹按 [05-materials-vgui-particles.md](./05-materials-vgui-particles.md) 差异化吸收），防止 Z-fighting。
2. **Morph 跨区顶点污染**：某些 PMX 口型 Morph（如 `[18] お`）会携带上万个异常下身/躯干顶点位移。VTA 提取器**必须严格按 `bp_face` 材质集过滤顶点**，并断言脸-颈接缝与下身位移严格为 `0.0000"`。
3. **源资产缺失贴图**：MMD/PMX 内裤等通用槽偶有缺 `tex/B.png` 等外链图，P0 盘点时必须核对全部引用贴图并只读拷贝至 `references/orig_tex/`。
4. **错绑与不对称原厂骨**：P0 必须核验左右对称件（丝带、裙根枢轴、双眼高光）的真实父骨与世界坐标镜像度；若右侧裙根枢轴天然偏前（部分源模右侧裙骨偏离对称位）须按左侧做 X 轴镜像对齐；若左右眼高光错绑单侧眼骨须归 `Head1` 并在 VTA 独立绕左右眼轴旋转。
5. **同前缀骨名匹配顺序**：映射带双下划线/前缀的骨名时（如 `jhdj__` vs `jhdj_`），长前缀必须排在短前缀之前匹配，防止跨腿拉丝。
6. **多源整合高差**：从不同 `.blend` / 不同服饰混拼配件时，切勿共用同一 Z 平移量，必须用参考共用件反解专属 `total_z_shift` 并断言 3D 误差 `< 0.01"`。

---

## 2. A-Pose / T-Pose 三轨并行骨架嫁接规范与 128 骨预算

> [!IMPORTANT]
> **立项必选（不强制一刀切）**：A-Pose 与 T-Pose 在 Source 1 引擎中经 1:1 全量动画实测**数学严格等价**（全骨 `prop_dq == 0.00°`、64 核心动画骨 × 31 标准挂点世界误差 `0.00e+00"`），统一复用公共库 [rig_pose_kit.py](../../../../dev/shared/lib/rig_pose_kit.py) 一键切换。**新角色开建前应由用户选定或按源模原生臂角推荐姿态模式**。

### 2.1 坐标系与比例尺

- **Source 1 约定**：Z-up 站立，面向 `-Y`、角色左侧 `+X`、上方 `+Z`；单位为英寸（`1 m = 39.37007874"`）。
- **接地校准**：鞋底最低点对齐至 **`z_min = 0.0200"`**（高跟鞋保持鞋底水平并留待 P3 启用双骨隔离足 IK；**非高跟仅鞋底加厚的厚底/平底鞋只需直接整体抬高使鞋底对齐 `z_min = 0.0200"`，无需额外做足部 IK 修复**），目标眼高 `$eyeposition 0 0 <eye_z>` 落在 **`57.4" ~ 60.7"`**（视角色体型调整 `MODEL_SCALE_3P`）。
- **零姿态强扭铁律**：严禁使用强扭躯干/四肢角度的 `POSTURE_CORRECTION` 或 `counter_rotate_biker_smd`；四肢仅用 **DQS（双四元数蒙皮）** 温和对齐所选目标姿态（完整覆盖 PMX `*D / *W / *捩 / *先EX` 辅助骨），并在 P1 运行 `rig_pose_kit.diagnose_standing_rig()` 完成站姿体检。

### 2.2 三种并行骨架姿态模式对比（`rig_pose_kit.build_ref_pose`）

| 模式 (`pose_mode`) | 肢体姿态契约 | 适用源模型 | 核心优势与注意事项 |
| :--- | :--- | :--- | :--- |
| **`tpose`**（标准 `0.0°` 正交 T-Pose） | 双臂严格水平 `0.0°`、双腿 `0.0°` 垂直、零外八脚、五指水平平直伸展 | VRChat / FBX 原生 T-Pose、大蓬裙/长发 MMD | 正交标准骨架布局；手臂张开远离裙摆与双马尾，绑骨最直观；须调用 `adapt_physics_smd()` 与 `patch_ragdoll_upperarm_constraints()` |
| **`custom_apose`**（自定义臂角 A-Pose，`arm_drop_deg=34~39°`） | 双腿严格 `0.0°` 垂直 + 零外八脚；双臂下垂角贴合源模原生角度 | 带硬质大肩甲/宽袖口/紧身短袖且原生 35°~40° A-Pose 的 MMD/PMX | 肩袖/腋下近零拉伸，同时享有垂直双腿与零外八脚；同样须调用 `adapt_physics_smd()` 与 `patch_ragdoll_upperarm_constraints()` |
| **`zoey_apose`**（经典官方 Zoey A-Pose） | 100% 沿用官方 `zoey_ref.smd` 旋转与姿态（手臂下垂、腿/脚微外八） | 历史成熟工程增量维护、或用户显式要求沿用旧基线 | 与历史成品比特级兼容，布娃娃 `$jointconstrain` 原样复用无需改动 |

### 2.3 68 骨正交轴向契约与布娃娃约束适配

1. **纯净 68 骨基线与零残留骨铁律**：新角色默认复用 `dev/shared/qc_templates/zoey_official_68_ref.smd`（或调用 `rig_pose_kit.load_zoey_ref_smd(valvebiped_only=True)` / `load_official_zoey_ref()`），**严禁夹带参考骨架中的第三方自定义残留骨名**；但增量维护时须注意不可误覆既有 `L/R_Clavicle` 旋转（见下方第 5 条）。
2. **`local_pos` 严格不变与零 `prop_dq` 铁律**：无论选哪种模式，全部 68 根 ValveBiped 骨在 `ref.smd` 中的父子局部坐标 `local_pos` 必须与官方基线 **严格一致（`< 1e-12"`）**，且 `proportions.smd` 全部骨骼局部旋转与 `ref.smd` 一致（`prop_dq == 0.00°`），确保 `a_proportions` 仅施加纯骨长位移 `prop_dp`。
3. **`tpose` / `custom_apose` 逐组轴向规范**（由 `rig_pose_kit.build_ref_pose()` 自动保证且内置 `SO(3)` / `det == +1` 硬断言）：
   - **躯干 7 骨（`Pelvis..Head1`）**：`0.0°` 改动，保留官方局部旋转；**左右锁骨（`L/R_Clavicle`）** 默认继承官方局部旋转，遇平肩 MMD/PMX 实测耸肩时按第 5 条做对称压肩；
   - **左右上臂 / 前臂**：`L_UpperArm` 世界阵 `+X=[cos d, 0, -sin d], +Y=[0, 1, 0], +Z=[sin d, 0, cos d]`，`R_UpperArm` 镜像正交 `+X=[-cos d, 0, -sin d], +Y=[0, 1, 0], +Z=[sin d, 0, -cos d]`（肘屈曲仍严格绕局部 `-Z` 向 `-Y` 前弯），`Forearm` 相对 `UpperArm` 为 `(0°, 0°, 0°)`；
   - **手掌 / 30 指骨 / 11 武器骨 / 前臂 VRD**：`L/R_Hand` 仅保留官方绕 `+X` 旋前角（`+70.4° / -70.5°`）并归零 `Y/Z` 歪腕；`Finger1..4` 基节绕 `+X` 补齐至 `±90°`（四指水平、指背朝 `+Z`），`Finger0` 补齐至 `±180°`，第 2/3 节全 `(0°, 0°, 0°)`；`Ulna/Wrist` 原样继承；**全部 11 根武器骨（严禁使用 `startswith("ValveBiped.weapon_")` 漏掉 `ValveBiped.L_weapon_bone`！）须调用公共库 `rig_pose_kit.align_weapon_bones_to_hands()` 按角色真实左右手握拳口袋精确对齐并保持 `prop_dq == 0.00°`**；
   - **下肢 8 骨**：`L/R_Thigh` & `L/R_Calf` 严格垂直向下 `+X=[0, 0, -1], +Y=[0, 1, 0], +Z=[+1, 0, 0]`；`L/R_Foot` 消除 `±7.5°` 外八与侧滚，默认纯 `Z` 倾角 **`-71.1°`**（与 29-trigger 双骨足 IK 完美兼容，`min_pair_dot > 0.64`）；`L/R_Toe0` 补齐至 `-90°` 严格水平朝 `-Y`。
4. **布娃娃 `$collisionjoints` 碰撞体与肩限位适配（仅 `tpose` / `custom_apose` 需要）**：
   - 调用公共库 **`rig_pose_kit.adapt_physics_smd(dst_phys, rig_world)`**（默认读取 `dev/shared/qc_templates/survivor_teenangst_physics.smd` 并剔除 6 挂点与 14 零碰撞 helper 骨输出纯净 68 骨碰撞体）同步旋转碰撞盒；
   - 原针对官模 `71.9°` A-Pose 的 `$jointconstrain "ValveBiped.Bip01_L/R_UpperArm" y limit -40 32` 在 T-Pose 下会限制手臂下垂（左右臂局部 `Y` 下垂方向互为反号：`L` 绕 `+Y`，`R` 绕 `-Y`）。对角色工程**本地**拷贝的 `animation_*.qci` 副本调用 **`rig_pose_kit.patch_ragdoll_upperarm_constraints(qci_text, pose_mode, arm_drop_deg)`** 自动放宽下垂侧 `Y` 限位（如 `0.0°` T-Pose 下左臂 `-20 103.9`、右臂 `-103.9 20`），**严禁修改 `dev/shared/sequences/` 只读母版**。
5. **平肩二次元模型防耸肩 & 走路减抬肩「三板斧」（因模实测，拒绝一刀切）**：
   - **成因与纯几何压肩原理**：官方 Zoey 为大溜肩（锁骨下倾 `-23.0°`），官方动画自带 `24°~30°` 大幅抬肩。在保持 **0 肩部 VRD、0 旋转作弊（`prop_dq == 0.00°`）** 前提下，可通过三项纯几何手段改善：
     1. 外移 `Clavicle` 枢轴至 `|X| = 1.58" ~ 2.07"`（将锁骨杠杆压至 `1.95" ~ 2.67"`）；
     2. 在 T-Pose 下叠加静态压肩角（常用 `23.0°`，中等幅值可选 `16.5°`）；
     3. 严控 `Clavicle` 权重点数（`85 ~ 335` 顶），胸口与衣领归 `Spine4`。
   - **三项可独立组合工具（固化于 `rig_pose_kit.py`，由单角色脚本按需传参调用）**：
     1. **短杠杆外移**（仅当 PMX 胸中 `左肩/右肩` 过近时，FBX/CS2 通常天然 `moved=False`）：`adjust_clavicle_pivots_for_short_lever(p_lc, p_rc, p_lu, p_ru, min_abs_x=1.60, max_lever_in=2.30)`；
     2. **内侧权重回流 `Spine4`（外移必配，防翘翘板凹陷与衣领顶下巴）**：`rebalance_clavicle_weight_to_spine4(v_pos, weights, clav_l_x, clav_r_x, ua_l_x, ua_r_x)`；
        > **成熟度提示**：上述第 1、2 项公共库函数基于几何杠杆原理实现并通过单元测试，**首次在具体角色上启用时必须加拍 `Stand_Rifle`、`WalkN_Rifle` 与腋下/衣领近景对比确认无拉扯塌陷**。
     3. **独立压肩角（与姿态模式解耦）**：对平肩源模（`UA.Z - Clav.Z > -0.50"`）按实拍观感在 `build_ref_pose(..., clavicle_drop_deg=...)` 选 `0.0°` / `16.5°` / `23.0°`（函数内置防二次叠加校验）。
   - **增量维护红线**：历史成品增量维护/02 扶正时，若原版肩线已验收自然，**严禁顺手用 `official_68` 覆盖原 `L/R_Clavicle` 旋转**（用 `load_zoey_ref_smd(old_ref, drop_6_attachments=True, valvebiped_only=True)` 并保持 `clavicle_drop_deg=0.0`，验证 5 动作肩高偏差 `<= 0.05"`）。

### 2.4 128 骨硬上限预算分配（官方 Zoey 88 骨精简账本）

> [!NOTE]
> **官方 Zoey 原生 `88` 骨已默认裁剪掉 `20` 根**（见 `rig_pose_kit.ZOEY_UNUSED_HELPER_BONES` + `DROP_6_ATTACHMENT_BONES`）：删去 **7 根无用原生 VRD**（`L/R_Elbow`、`L/R_Knee`、`L/R_Bicep`、`hlp_gluteus_L`）+ **7 根官方头发/枪套物理骨**（`jiggy_hair_*`、`jiggle_holster`）+ **6 根零权重挂点辅助骨**（`attachment_armL_T/R_T`、`attachment_bandage_*`、`forward`，配套 `dev/shared/qc_templates/attachment.qci` 无损转挂至 `Forearm / Thigh / Head1`，并追加 `weapon_bone` / `L_weapon_bone` 双武器挂点，共 **`31` 个标准挂点**）→ 得到纯净 **`68` 骨基线 `zoey_official_68_ref.smd`**（`64` 核心官骨 + `4` 前臂旋前 VRD）。

| 骨骼分组 | 数量 | 说明与取舍策略（合计严格 `<= 128`） |
| :--- | :---: | :--- |
| **纯净核心 Zoey `ValveBiped`** | **`64`** | 含躯干、四肢、30 指骨、11 武器骨（其中 6 根为辅助武器骨，仅极限紧骨时评估删减）；**眼球视线烘焙进 VTA** 省出 2 骨 |
| **前臂旋前 VRD**（已包含在 `68` 骨基线内） | **`4`** *(可降 `2` 或 `0`)* | 常规保留官方 `L/R_Ulna`、`L/R_Wrist`（`64 + 4 = 68`，防麻花腕更平滑）；**若触碰 128 骨上限**，可采用精简前臂方案连同这 4 根官方前臂 VRD 一并删去，改用 **2 根手腕（手捩/`Hand` 控）VRD**（净省 2 骨 → `66`），或在纯长袖角色全删（净省 4 骨 → `64`） |
| **双骨隔离足部 IK Helper** | **`0` 或 `2`** | **先检鞋型**：仅高跟鞋（或确需隔离驱动的特殊鞋型）增设 2 根 `*_foot_l/r`（挂 `Calf`）；非高跟仅鞋底加厚的平底/厚底鞋无需足 IK 修复，仅整体抬高接地即可（可省出 2 骨给裙/发/饰品，详见 [03-vrd-footik-jiggle.md](./03-vrd-footik-jiggle.md)） |
| **裙根 VRD + 二级物理骨** | **`58 ~ 62`** | 严控总骨 `<= 128`，父骨索引严格排在子骨之前（裤装/无裙角色可将裙骨预算全让给头发/披风/挂饰） |

### 2.5 关键骨架与动画防呆铁律

1. **非 Zoey 二级骨零 Delta 铁律**：严禁“深拷贝 `rig_world` 再覆盖 68 根官骨”来拼 `ref.smd`（会在发/肩披/裙二级骨上残留高达 `4"~6"` 的虚假 `a_proportions` 位移 Delta，进游戏直接把双马尾压成丸子、蝴蝶结拉冲天）；必须按父→子拓扑调用 `rig_pose_kit.build_zero_delta_ref_with_secondary()`，断言位移差 `< 1e-6"`、旋转差 `< 1e-6 rad`。
2. **严禁擅改肩披/袖饰原父骨**：遵循源资产真实父骨归属（例如原挂 `UpperArm` 的大肩披若被错改挂 `Clavicle`，垂臂与持枪时肩披僵在锁骨不动，下方袖子会直接穿出肩披）。
3. **倒地腿部反折修复（双保险）**：`Pelvis` 严格置于左右大腿根中点（`L/R_Thigh local YZ ≈ [0.0, 0.0]`）；QC 写入 `$ikautoplaylock "rfoot" 0 1` 与 `$ikautoplaylock "lfoot" 0 1`（复用 `dev/shared/qc_templates/ikautoplaylock.qci`）。
4. **肩颈净空与走路肩线**：保持 `Neck1` 至 `UpperArm` 合理垂直落差（尽量不窄于 `-1.2"`），在 P1/P2 调用 `diagnose_standing_rig(..., mdl_bytes, vvd_bytes)` 同步核验站姿与 `WalkN_Rifle` 肩线峰值。

---

## 3. 3P QC 标准必填指令头与挂点校准

### 3.1 3P QC 标准必填指令头

新建角色编写 3P QC（及 `_light` QC）时，可直接复用公共库 [mesh_smd_kit.py](../../../../dev/shared/lib/mesh_smd_kit.py)（含 `write_bodypart_smd`、`write_vta`、`write_definebones_qci`、`smooth_weight_cliffs`、`unify_coincident_weights`、`sync_qc_templates_and_anims`、`write_3p_qc`），并在 P2 调用 [pack_pipeline_kit.py](../../../../dev/shared/lib/pack_pipeline_kit.py)（`compile_qc_nekomdl`、`verify_compiled_3p_mdl`、`verify_tpose_and_phy_constraints`）执行编译与门禁核验；除 `bodypart`、`$definebone`、VRD/Jiggle 与序列 QCI 外，**以下全局指令头缺一不可**（根据当前角色实测重心与眼高填入具体数值）：

```qc
$modelname "survivors/survivor_teenangst.mdl"
$DiscardVertexAnimationNormals      // 必填！防止 VTA 覆盖 3P 球面化脸法线并避免高模 VTA 膨胀/报错
$surfaceprop "flesh"
$contents "solid"
$illumposition 0 -0.861 32.0        // 按实际模型重心微调
$eyeposition 0 0 <eye_z>            // 必填！按实测左右眼心高度写入（通常 57.4 ~ 60.7）
$maxeyedeflection 30                // 必填！配合 VTA eyes_updown / eyes_rightleft 视线追踪
$forcephonemecrossfade              // 必填！语音口型平滑过渡
$ambientboost                       // 推荐：改善暗图人物立体感
$mostlyopaque                       // 必填！含 $translucent 薄纱/翅膀时稳定深度排序，缺失会严重穿帮
```

### 3.2 挂点（`attachment.qci`，标准 `31` 挂点）与 3/4/5 槽位双态防穿模规范

`dev/shared/qc_templates/attachment.qci` 仅提供**标准髋关节/躯干基线起手坐标**（含 `29` 个常规挂点 + `2` 个标准第三人称武器挂点 `weapon_bone`/`L_weapon_bone`，合计 **`31` 挂点**；历史上曾因某高腰角色的 `Pelvis` 偏移补偿被误存入公共模板，导致多款后续模型腰部道具集体悬高 `~4.73"`）。新建或返工角色时**必须结合具体模型的骨骼与含外套/背包/裙撑的外表面轮廓实测定制**，禁止不经验证直接复制硬编码数值：

> [!IMPORTANT]
> **核心机理（3/4/5 号槽位「手持 vs 挂身」双状态严格分离）**：
> - **状态 A · 第三人称拿在手上（`EF_BONEMERGE`）**：全部 **15 种官方近战**、**电锯**、**全部枪械**以及 **3/4/5 号槽全部 9 种官方与工坊道具**（胆汁 `w_eq_bile_flask`、燃烧瓶 `w_eq_molotov`、土制炸弹 `w_eq_pipebomb`、急救包 `w_eq_medkit`、电击器 `w_eq_defibrillator`、燃烧/高爆弹药包 `w_eq_*_ammopack`、止痛药 `w_eq_painpills`、肾上腺素 `w_eq_adrenaline`）均直接通过 `EF_BONEMERGE` 绑定到 **11 根武器骨**（其中 3/4/5 槽道具 100% 绑 `ValveBiped.weapon_bone`，仅电击器双电极板左手额外绑 `Bip01_L_Hand`），**与腰背 `$attachment` 无关**；只要调用 `rig_pose_kit.align_weapon_bones_to_hands()` 校准 11 根武器骨并补齐双武器挂点，全部武器与 3/4/5 槽手持物品一次性全部归位掌心。
> - **状态 B · 未手持挂在身上（`$attachment`）**：收起挂于腰/背/腿时才使用 `$attachment`——3 号槽左腰由 `molotov`（燃烧瓶）与 `grenade`（土雷 + 胆汁瓶共用）控制；4 号槽后背由 `medkit`（急救包 + 电击器 + 弹药包共用）控制；5 号槽右腰由 `pills`（止痛药 + 肾上腺素共用）控制。

| 挂点分组 | 父骨骼（常用） | 逐模实测分析要点与定制策略 |
| :--- | :--- | :--- |
| **腰部 3/5 槽与特效**<br>`pills` / `molotov` / `grenade` / `bleedout` | `Bip01_Pelvis`<br>*(大蓬裙可选 `Bip01_Spine`)* | 1. **高度对齐腰带/腰封**：对照 `a_proportions` 后的 `Pelvis` 世界高度与模型实有腰带/裙腰 Z 范围，避免因 `Pelvis` 抬高或误用高腰补偿而把药瓶/燃烧瓶挂到胸下肋部；<br>2. **按外套/开衫外表面外推（防埋衣）**：遇到宽松毛衣、粗针织开衫、厚外套下摆或腰侧挂饰/能量环时，**必须按衣服最外层轮廓（而非素体腰围）外推** `pills`（右腰 5 号槽）与 `grenade`/`molotov`（左腰 3 号槽），避免瓶身 1/3~1/2 埋进衣摆；同时在 `Calm_Pan`（垂臂防夹臂）、`AimMatrix_Rifle_Standing`（扭腰防埋肋）与下蹲（防撞上翻裙褶）下核验净空与外倾角（大蓬裙参考思路：`pills` 改挂 `Bip01_Spine`、外扩并外倾贴合蓬裙坡面）。 |
| **腿部手枪**<br>`pistol` / `eholster` | `Bip01_R_Thigh`<br>`Bip01_L_Thigh` | 1. 注意 68 骨精简后 `pistol` 已转挂 `R_Thigh`（无 `jiggle_holster`）；若裙摆下摆、侧挎包或大腿蝴蝶结占用了大腿外侧空间，必须按实际网格半径外推 `pistol`（大蓬裙外扩参考半径可达 `r≈9.5"`）；<br>2. 若保留 `eholster`（双枪左腿套，源自官方 Francis），须核对左腿网格半径与挎包/裙边避让（通用模板 `(2.50, -1.00, 3.00)` 较官方 Francis `(5.12, -2.21, 5.10)` 更靠内，有裙/挎包角色易穿模）。 |
| **背部武器与 4 槽补给**<br>`primary` / `medkit` / `melee` | `Bip01_Spine4` | 按 02 手册直立两段式脊柱扶正后，`Spine4` 通常比弯腰官模 Zoey 靠前 `~1"~2"`；若角色还有后背背包/兔耳、蝴蝶结、披风、长双马尾或后腰饰件基座，须核验 `medkit`（急救包/电击器/弹药包共用）、`primary`、`melee` 是否陷入背部、穿背包或悬空过远，必要时沿 `Spine4` 后向/上下适度微调。 |
| **头部与手电**<br>`eyes` / `mouth` / `forward` / `survivor_light` | `Bip01_Head1`<br>`Bip01_Spine2` | 按实测眼心/唇心坐标校准 `eyes`/`mouth`/`forward`；核验 `survivor_light` 局部基向量是否朝角色正前方（严禁旋转错轴导致手电光朝天或朝侧）。 |
| **第三人称手持武器**<br>`weapon_bone` / `L_weapon_bone` | `ValveBiped.weapon_bone`<br>`ValveBiped.L_weapon_bone` | **必填双挂点**（均为 `0 0 0 rotate 0 0 0`，使总挂点数由 `29` 升为 **`31`**），与官方 L4D2 角色挂点契约完全对齐；配合 P1 `rig_pose_kit.align_weapon_bones_to_hands()` 校准全部 11 根武器骨，一次性覆盖全部 15 种官方近战（`L_weapon_bone` 控棒球棍/板球拍/消防斧/铁铲/草叉/迪吉里杜管，`weapon_bone` 控平底锅/砍刀/撬棍/警棍/匕首/武士刀/电吉他/高尔夫球杆/防暴盾/电锯）、全部枪械/双枪（`weapon_bone_Clip2` 同频对齐左手）以及全部 3/4/5 槽手持物品。 |

### 3.3 历史成品（含 1 转 8）零损增量应用武器骨与双挂点修复规程

针对已定型角色（单人版或 1 转 8 套件）补修第三人称近战手持位置与挂点时，**严禁重跑网格/VRD/物理骨/1P/VGUI**，严格按以下零损增量流程执行：

1. **三零不变量与左右手 Z 轴镜像暗坑**：
   - 全部 11 根武器骨（`rig_pose_kit.ZOEY_WEAPON_BONES_11`，显式包含 `ValveBiped.L_weapon_bone`）必须保持 **0 蒙皮权重、0 VRD、0 物理骨**，且严格 **`prop_dq == 0.00°`**（严禁旋转作弊，仅做纯平移 `dp_R / dp_L`）；
   - **严禁将右手平移直接套给左手**：官方 Zoey 的 `L_weapon_bone` 相对 `Bip01_L_Hand` 的本地 Z 轴未与右手自然镜像，必须统一调用公共函数 `rig_pose_kit.align_weapon_bones_to_hands(prop_world, ref_world, align_clip2=True)`，按左右手在官方 4 大近战动画下的真实握拳口袋差值分别求解。
2. **仅原位替换 11 行实现 `0.00000000"` 严格零 VVD 漂移**：
   - 先备份 `proportions.smd`、全部 `bp_*.smd`、`DefineBones.qci`、`attachment.qci` 及编译产物至 `rollback/`；
   - **严禁触碰 `ref.smd`**（`ref.smd` 须保持官方 `local_pos` 不变，偏移仅通过 `proportions.smd` 经 `a_proportions` 生效）；
   - **严禁整表重算并覆写 128 骨的欧拉角或 `DefineBones.qci`**（全表 6 位小数反算会在其余 117 根非武器骨引入 `~1.6e-5"` 舍入微漂）；正确做法是仅原位替换 `proportions.smd`、全部 `bp_*.smd` 与 `DefineBones.qci` 中那 **11 根武器骨对应的 11 行**，其余非武器骨逐字保留不动，实测可保证 3P VVD 全部顶点漂移严格为 **`0.00000000"`**。
3. **四处必同步的配套脚本与门禁**：
   - `source/shared/attachment.qci`：保留该角色已精校的全部 29 个腰/背/腿/头挂点不动，末尾追加 `$attachment "weapon_bone"` 与 `$attachment "L_weapon_bone"`（共 **31** 挂点）；并确认 `p1_build_3p.sync_qc_templates_and_anims` 已保护本地自定义 `attachment.qci` 不被公共模板静默覆写；
   - `scripts/single/p1_build_3p.py`：在武器骨填充处接入 `rpk.align_weapon_bones_to_hands(rig_world, zoey_world, align_clip2=True)`，防止日后全量重跑时回归；
   - `scripts/single/p2_compile_base.py` 与 `scripts/pack8/{config.py, s2_verify_and_publish.py}`：将 `EXPECTED_3P_ATTACHMENTS` 由 `29` 升为 **`31`**（注意在 `del mdl` 之前读取 `len(mdl.attachments)`），显式断言 `"weapon_bone"` 与 `"L_weapon_bone"` 存在，并接入 `rpk.diagnose_melee_weapon_grip(mdl_b, vvd_b)` 门禁（断言 `pass == True`，关键返回字段：`pocket_err_R_in`、`pocket_err_L_in`、`max_excess_vs_zoey_in`）；
   - 若该角色同步维护轻量贴图版（`*_lite`），在全 8 人正式版过门禁发布后，重新执行 `build_lite_textures.py --version <ver>` 同步刷新轻量版模型载荷，确保正式版与轻量版逐模型一致。
4. **离线挂载与全近战握持核验门禁**：P2/P7/Pack8（及每次修改 `attachment.qci` 或武器骨后）必须完成两步验证：
   - 运行 `rig_pose_kit.diagnose_melee_weapon_grip(mdl_bytes, vvd_bytes)` 断言全 15 种官方近战 + 步枪/手枪（可经 `extra_custom_weapons` 附加常用工坊武器）`pass == True`、`pocket_err_R/L <= 0.15"`、`prop_dq == 0.00°`、31 挂点含双武器挂点；
   - 在 Blender 中将官方世界模型（挂身态 `w_eq_painpills`/`w_eq_molotov`/`w_eq_pipebomb`/`w_eq_medkit` + 手持态典型 `L_weapon_bone` 与 `weapon_bone` 近战 `w_bat`/`w_fireaxe`/`w_frying_pan`/`w_katana` + `w_rifle_m16a2`）按成品 `.mdl` 二进制挂点与 `EF_BONEMERGE` 矩阵渲染到对应姿势，**通过图像查看工具亲眼确认**腰背挂点不埋衣不悬肋、武器手柄严密落在掌心虎口无脱手悬空后方可定型。

---

## 4. 零减面 BodyPart 分块与共点权重门禁

- **禁止减面**：保留所有有效几何（仅剔除隐藏面与退化零面积面）。
- **4 ~ 7 个 BodyPart 合理分块（及可选 `$bodygroup` 换装件）**：
  - 确保单模型/单 StripGroup 顶数严格低于 **`< 65,535` 顶点**且 `max(indices) < numVerts`（VTX `Vertex_t::origMeshVertID` 与 `pIndex` 均为 16-bit `unsigned short`，超限会被 NekoMDL 静默截断回绕在 `65,536`；而静态 Mesh 的 `numIndices` 为 32 位 `int`，引擎与 NekoMDL 2.3.0 **无所谓 `43,333` 面的硬上限**，全 3P 材质加 `$nodecal 1` 即可避免触及动态贴花缓冲）；
  - `bp_face` 固定为 `BodyPart[0]` 独立承载 VTA；所有真半透明材质独立置于末尾 BodyPart 并按**由内到外**排序（需参与面部 VTA 的眼部透明叠片除外，随 `bp_face` 置于 `[0]` 内末尾）；
  - 帽子/眼镜/披风等可开关配件可按需拆为 `2-model`（`mesh` + `blank`）`$bodygroup`（跨可选部件接缝仍须保证共点权重一致）。
- **三权重与跨 BodyPart 共点权重统一**：
  - 每顶点严格截断并归一化至 **`<= 3` 骨骼权重**；
  - 跨全部 BodyPart 接缝按 SMD `%.6f → float32` + 错格并查集统一共坐标顶点簇权重，硬门禁 **`coincident_vertices_with_different_weights == 0`**；
  - **前臂 VRD 与 3 权重冲突防雷**：在 `Forearm -> Ulna -> Wrist` 区间每顶点最多占相邻 2 根前臂骨，防叠加上臂/手骨突破 3 权重。
- **局部分簇法线平滑**：仅在同材质同 UV 且法线点积 `>= -0.3` 同侧平滑，严禁混算双面反向法线导致发黑。

---

## 5. 面部表情（59 官控 + `mouth 0` + 22 帧 VTA）与口腔防穿洞

- **官方控制器标配与可见口型门禁**：
  - QC 必须包含 `mouth 0 "mouth" "ValveBiped.Bip01_Head1" 0 1 0`、全部 **59 个 L4D2 官方 `flexcontroller`**（精确对齐 `right_lid_squinter`、`left_lid_squinter` 与 `jaw_drop@42`），以及 **`localvar` 互斥归一 + 完整 `%mouth = min(1, %mouth_open + %mouth_round*0.75 + %phoneme_ee*0.55 + %phoneme_oo*0.45 + %mouth_wide*0.30)`** 合成规则（缺 `%mouth` 联动或系数偏弱会导致实机“说话嘴不动”）；
  - 原生唇部 `dz` 偏小（如 `< 0.40"`）时须适度放大 VTA 开口位移并使 `jaw_drop` 系数达 `~1.05`，在 Blender 模拟 L4D2 实机台词典型权重 **`jaw_drop = 0.5 / 1.0`** 核验清晰可见张口；
  - 眼球 4 帧（`eyes_up/down/left/right`）绑定 `eyes_updown` / `eyes_rightleft`；`_light` 过场模型同步继承。
- **嘴部闭合策略双档选配（不强制一刀切，按用户偏好选定）**：
  - **背景成因（客观规律）**：L4D2 官方 `scenes.image` 中 Zoey 缺少 L4D2 四人的 `Serious` 闭嘴表情（说话 VCD 有 **68.6%** 拖尾 `gruff`/`smile`/`concerned` 等表情），且客户端无限 `LOOP` 的 `exp_idle_02/03`（Zoey）、`exp_angry_level_1`（Zoey/Louis/Rochelle）会在 **`jaw_drop == 0`** 时高权重驱动 `stretcher`、`part`、`mouth_drop`、`lower_lip`、`upper_raiser` 与 `jaw_clencher`。在二次元 22 帧 VTA 中，`mouth_open (A)`、`mouth_wide (E)`、`phoneme_ee (I)` 均带明显垂直开口，因此不同映射策略会呈现两种截然不同但各有拥趸的观感，立项或精修时**建议主动让用户二选一**：

  | 策略档位 | 适用偏好与实机观感 | QC 映射做法 |
  | :--- | :--- | :--- |
  | **档位 A：官模级干净闭颌档** *(默认推荐，防“说完不闭嘴”)* | 说话元音饱满、**说完即闭、待机与轻度战斗无假张嘴**（Zoey/Louis/Rochelle `exp_idle`/`exp_angry_1` 严格 `0.0 mm` 闭颌，行为与官方生还者模型一致） | 保留 22 帧原生 `A/I/U/E/O` + 移植官模数学门控（下方标准模板）：补齐 `jaw_clencher` 下颌锁、`mouth_drop` 只随 `jaw_drop` 放大、`%jaw_gate` 隔离闭颌控制器对 `E/I` 开口帧直通 |
  | **档位 B：二次元生动微张档** *(保留“微张/拖尾”可爱特性)* | 表情幅度更活泼饱满，Zoey/Louis/Rochelle 在待机、轻度战斗与说话拖尾时会带持续微张/半张嘴感（不少玩家觉得二次元角色这样更灵动可爱） | 保留宽松直通映射：`stretcher`/`part`/`mouth_drop`/`lower_lip` 按低权重直接参与 `mouth_wide`/`phoneme_ee`/`mouth_open`，不加 `%jaw_gate` 强截断 |

  - **官模级干净闭颌档（档位 A）标准 QC 模板**（仅保留 22 帧体系并移植官模数学门控，优于硬套 90 条写实 FACS 规则——兼具饱满元音口型、防叠加 `%mouth_scale` 保险丝与干净闭颌，在角色工程 `scripts/single/p1_build_3p.py` 中生成写入）：
    ```qc
    localvar lip_suppress
    localvar jaw_blend
    localvar jaw_eff
    localvar jaw_gate
    localvar fn_sum
    localvar fn_gate
    localvar pk_sum
    localvar pk_gate
    localvar raw_open
    localvar raw_round
    localvar raw_oo
    localvar raw_ee
    localvar raw_wide
    localvar mouth_sum
    localvar mouth_scale
    %lip_suppress = max(0,1-min(1,presser*0.90+bite*0.65))
    %jaw_blend = jaw_drop/(jaw_drop+jaw_clencher+0.0001)
    %jaw_eff = min(1.15,jaw_drop*%jaw_blend)
    %jaw_gate = min(1,%jaw_eff*2.50)
    %fn_sum = left_funneler+right_funneler
    %fn_gate = max(%jaw_gate,min(1,max(0,%fn_sum-0.90)*1.10))
    %pk_sum = left_puckerer+right_puckerer
    %pk_gate = max(%jaw_gate,min(1,max(0,%pk_sum-0.60)*1.25))
    %raw_open = min(1,%jaw_eff*(0.75+min(0.35,(left_mouth_drop+right_mouth_drop)*0.175)))*%lip_suppress
    %raw_round = min(1,max(lip_pucker,%fn_sum*0.28*%fn_gate))*%lip_suppress
    %raw_oo = min(1,%pk_sum*0.45*%pk_gate)*%lip_suppress
    %raw_ee = min(1,(left_part+right_part)*0.42*%jaw_gate)*max(0,1-min(1,%jaw_eff*0.70))*%lip_suppress
    %raw_wide = min(1,max(mouth_widen,(left_stretcher+right_stretcher)*0.42*%jaw_gate))*max(0,1-min(1,%jaw_eff*0.55))*%lip_suppress
    %mouth_sum = max(0.001,%raw_open+%raw_round*0.85+%raw_oo*0.45+%raw_ee*0.60+%raw_wide*0.35)
    %mouth_scale = min(1,1.05/%mouth_sum)
    ```
  - **验收与非元音表情微缝说明**：选用档位 A 后应直接解包 `.mdl` 字节码验算 Zoey/Louis/Rochelle 待机与轻度战斗闭颌、`phonemes.vfe` 核心元音（`aa/eh/iy/ow/uw`）清晰、`m/p/f` 为 `0.0 mm` 及 HLMV 手动滑块正常；另注意 Zoey 待机与受击常带 `corner_depressor ≈ 0.45~0.64`，若 `mouth_sad` / `smile` 选用本身带 `2~5 mm` 呼吸缝的二次元 Shape Key，近景会呈现可爱的微撇小嘴缝——按用户喜好决定保留，或在要求绝对严密闭唇时改绑闭唇键/压低 `%mouth_sad` 系数至 `~0.18`。
- **左右独立眨眼与眼球防穿皮**：PMX 仅有双眼闭合 `まばたき` 时按 `x` 轴拆为左右独立闭眼；闭眼/半闭眼帧将眼球及高光向脑后（`+Y`）平滑内收 `+0.14"`，防止 `half_closed` 穿眼皮。
- **脸部球面法线**：对正面脸皮应用 `75% ~ 100%` 球面化法线平滑，防止暗处强光/手电筒下鼻梁与脸颊硬折阴影。
- **口腔内壁远距 Z-fighting 根治**：深红口腔内壁与牙齿基态向脑后（`+Y`）退让 `0.24" ~ 0.28"`，闭嘴距唇皮净距硬门禁 **`>= +0.30"`**（推荐 `>= +0.50"`），开口帧平滑归位。
- **无原厂 Morph 源模降级思路**：若 FBX/CS2 源资产缺少完整日文口型/眨眼 Shape Key，仍保留 59 官控契约（避免引擎报缺控制器），至少基于面部顶点区/下颌骨合成最小闭眼与张嘴帧写入 VTA，严禁留下空壳越界帧。

---

## 6. 贴身衣/双层紧身衣与内裤 8 姿态零穿模算法

### 6.1 内裤/打底裤 8 姿态零穿模四步法（在单角色 P1 脚本中按模实测实现）

1. **100% 皮肤重心同步权重**：每个内裤顶点直接从最近皮肤三角面重心插值获取骨骼权重（绝不在迭代中乱混权重）。
2. **最近面重心法线（严禁半径平均法线）**：半径平均法线会在裆底窄槽吞入对面大腿内壁（`±X`）把中线顶歪；只用最近皮肤三角面重心插值法线，并在中缝 `|X| < 1.2"` 屏蔽指向中线的分量（退化回退向量须以 `Pelvis_Y` 为中心，不可写死 `Y = 0`）。
3. **悬空饰件拓扑平滑**：若带悬空系带/蝴蝶结，采用带 L2 正则的微调 + **6 轮拓扑拉普拉斯权重平滑**防尖刺。
4. **8 组极限姿态投影梯度上升外推**：覆盖站立、跨步、80° 深蹲、90° 高抬腿等 8 姿。
   - **排雷（大腿正负号与乘序）**：面向 `-Y`、左 `+X`、上 `+Z`，绕 `+X` 正角是**后踢腿**、负角才是前抬！且必须「先 `Y` 外展再 `X` 屈伸」，务必在脚本中校验脚部真实坐标位移方向（`verify_pose_kinematics`）防正负号写反。
   - **视觉验收铁律**：隐藏外裙用 **「鲜红皮肤 vs 纯白内裤」** 高对比实拍确认 `0` 像素穿出（净空 `min_sd > 0`）。

### 6.2 双层紧身衣/短外套/弯肘与裙摆防穿模

- **双层胸背同频权重**：紧身内衬与外束胸/短外套/腰带在 `Spine / Spine1 / Spine4` 跨骨区须 100% 空间映射同频权重（禁止两层权重差过大导致弯腰持枪撕裂）。
- **遮死皮肤安全裁切 vs 保留原手臂**：被不透明外套/灯笼袖永久遮死的内部皮肤可留足 `+2.1"` 安全带后裁切；**严禁缩细裸露手臂皮肤**，应保留原手臂几何，改对外套后肘弧面施加宽缓高斯微蓬松（同步双面共点坐标）。
- **裙摆去权重断崖**（有裙角色）：裙身禁止存在 `L1 >= 1.2` 的相邻顶点权重断崖边（特别是腰际 `Pelvis/Spine ↔ Skirt_*` 及合并子骨处），通过方位角重分配 + 16 轮逆距离拓扑 Laplacian 平滑清零至 **`0`**。
- **裤装/紧身裤角色**：重点保证胯部与膝关节前后弯折过渡带宽缓连续、内外层裤缝/腰带与皮肤同频权重，跳过裙摆断崖步骤即可。
