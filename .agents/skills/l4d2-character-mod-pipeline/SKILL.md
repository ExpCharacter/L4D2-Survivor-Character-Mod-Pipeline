---
name: l4d2-character-mod-pipeline
description: L4D2 生还者角色 Mod 标准化全流程制作、精修与 1 转 8 打包验收指南（不适用于地图、插件、独立武器或特感）。
---

# L4D2 生还者角色 Mod 标准化全流程与验收指南

> [!IMPORTANT]
> **总原则（公共底座复用 + 逐模分析传参，拒绝死搬硬套）**：本指南沉淀经过多套不同体型、服饰与资产格式验证的**工程流程、可复用公共函数库、排雷思路与离线硬门禁**。公共模块仅封装跨角色通用的底层算法与门禁校验；实战中务必**具体模型具体分析**——先对源资产实测盘点（原生臂角/腿长、体型比例、服饰剪裁与裙/裤/薄纱/饰品结构、材质通道与隐藏叠面），再由单个角色工程调用公共函数并**传入针对当前模型实测的参数**（姿态模式、骨架/权重方案、VRD/物理参数、挂点坐标与材质档位），严禁不经实测机械套用其他角色的硬编码参数。

本 Skill 聚焦 **L4D2 生还者角色 Mod 标准化工程体系**：
- A-Pose / T-Pose 三轨并行、P1 直立两段式脊柱与 `Pelvis_Y` 对齐标配；
- **P1 开建即一步到位的 11 武器骨掌心对齐 + 31 标准挂点**（全近战/枪械/3~5 槽手持与腰背挂身双态）；
- 方案 A2 零克隆序列、按鞋型判别的足部接地 / 高跟双骨隔离足 IK、NekoMDL 2.3.0；
- 纯 `VertexLitGeneric` 零前置优先、1P 标准 Z-up 原生 59 骨与腕部防反撬权重、官模级嘴部闭颌门控、10 道离线二进制硬门禁。

**主指南导航**：[1. 工具链与安全红线](#1-固定工具链分工与环境红线) · [2. 公共底座与复用边界](#2-公共底座与复用边界抽离公共原语--逐模传参定制) · [3. 工程架构与流水线](#3-统一工程架构脚本命名与执行流水线) · [4. 按阶段参考手册](#4-按阶段渐进参考手册进入对应阶段前只读一份) · [5. 10 道离线硬门禁](#5-最终交付-10-道离线硬门禁速查任一不通过严禁交付)

---

## 1. 固定工具链、分工与环境红线

> [!NOTE]
> **路径约定**：未带盘符的相对路径均以**当前 L4D2 工作区根目录**为基准；Blender 与 L4D2 为外部软件，可通过环境变量 `BLENDER_EXE` / `L4D2_ROOT` 或工程配置指定本机实际安装路径。

### 1.1 工具链与环境分工

| 工具 / 模块 | 工作区相对路径 / 外部默认路径 | 硬性约束与协同分工 |
| :--- | :--- | :--- |
| **便携 Python**（含 `numpy`/`PIL`） | `tools/python/python.exe` | 拼图、VTF/VGUI 编码、SMD/MDL/VPK 二进制核验一律用此环境；附加库（`datamodel`）位于 `tools/lib` |
| **NekoMDL 编译器（唯一允许版本）** | `tools/nekomdl-v2.3.0/nekomdl.exe` | 3P、`_light` 与 1P **严禁**使用官方 `studiomdl.exe` 或旧版 `nekomdl v2.1.0` |
| **反编译 / 预览工具** | `tools/source2viewer/Source2Viewer-CLI.exe`、`tools/crowbar/`（Crowbar）、`tools/hlmvplusplus/`（HLMV++） | 工作区内自包含便携工具 |
| **Blender MCP（可选，交互排雷）** | 若当前环境已配置 Blender MCP 插件 | **改前先出等价预览图**：用户提出修改需求时，优先用持久化无头会话加载编译态模型出游戏内等价预览图、查材质像素 Alpha、共面闪面、翻转法线与视口帧差，大幅降低盲改返工成本；未配置时可直接用 Blender CLI 离线脚本（见 [examples/](./examples/README.md)）替代 |
| **Blender 5.x CLI（批量回归出图）** | `<BLENDER_EXE>`（默认环境变量 `BLENDER_EXE`，如 `<SteamLibrary>/steamapps/common/Blender/blender.exe`） | P6 VGUI、P7/S3 固定构图多宫格批量回归与 FBX 一次性提取；内置 Python 无 `PIL`，仅输出单帧 PNG |
| **官方 VPK 工具** | `<L4D2_DIR>/bin/vpk.exe`（默认环境变量 `L4D2_ROOT`） | 先在**纯 ASCII 临时目录**打包再重命名中文 VPK；解析 `vpk.exe l` 过滤 `cdynamicfunction:` |
| **SourceIO 解析库** | `tools/_sourceio` | Windows 下读完 `MdlV49` 需 `del mdl` 释放句柄，再清理临时目录 |

> [!WARNING]
> **Windows 完整性标签排障**：若 `nekomdl.exe` 报 `0xC0000142` 或便携 Python 加载 `_ctypes` / `PIL._imaging` 失败，运行 `icacls "tools\nekomdl-v2.3.0\nekomdl.exe"` 检查是否被沙盒打上继承性 `Low Mandatory Level` / `Everyone:(DENY)(DC)`；若命中，需用户在管理员 PowerShell 对工作区根目录执行 `icacls "<WORKSPACE_ROOT>" /reset` 与 `icacls "<WORKSPACE_ROOT>" /setintegritylevel "(CI)(OI)M"` 恢复。

### 1.2 不可触碰的安全红线

1. **只读保护**：严禁修改原始 PMX/FBX/CS2 源目录、历史归档参考工程、旧版本 `build/` 发布目录、以及游戏官方文件。
2. **先备份再改动**：任何重跑 P3/P4、覆写源码/VRD 或修改游戏目录前，必须先备份到工程内 `rollback/`。
3. **部署门禁**：成品验收完成前**严禁自动写入** `left4dead2\addons\` 或 `addonlist.txt`。获用户确认部署时：确认 `left4dead2.exe` 已退出；`addonlist.txt` 必须用 Python 原生 **`gbk` / `gb18030` 无 BOM + LF 换行**读写（严禁 UTF-8 编辑器覆写），部署前先备份并核验 SHA-256。
4. **版权红线**：标注“仅限自用/禁止二配”的 MMD/PMX 资产仅做本地自用包，严禁公开发布。

---

## 2. 公共底座与复用边界（抽离公共原语 + 逐模传参定制）

跨角色共用的只读公共逻辑统一抽离归档于 **`dev/shared/`** 与 **`tools/`**；新建角色工程（`dev/<char>/scripts/`）按需导入公共函数并**传入针对当前模型实测的参数**，严禁反向污染公共底座或把单角色硬编码参数直接搬运到新模型：

| 目录 / 模块 | 可直接复用的通用能力（支持按模传参） | 逐模定制边界与注意事项 |
| :--- | :--- | :--- |
| [dev/shared/lib/config_8in1.py](../../../dev/shared/lib/config_8in1.py) | `WORKSPACE_ROOT`、`NEKOMDL`、`VPK_EXE`、`SURVIVORS`、`OfficialVpkLoader`（含 `read_from_layer`）、`read_vpk_index/payload`、`inspect_mdl_bytes` | 仅调用上述跨角色通用接口；忽略模块内可能保留的旧工程兼容常量 |
| [dev/shared/lib/rig_pose_kit.py](../../../dev/shared/lib/rig_pose_kit.py) | `load_zoey_ref_smd`、`load_official_zoey_ref`、`build_ref_pose`（三模式并行 + 压肩角）、`build_zero_delta_ref_with_secondary`、`write_skeleton_smd`、`adapt_physics_smd`、`patch_ragdoll_upperarm_constraints`、`load_official_59_arms_zup`、`diagnose_standing_rig`、**`ZOEY_WEAPON_BONES_11` + `align_weapon_bones_to_hands` + `diagnose_melee_weapon_grip`**（全 15 种近战 + 枪械第三人称握持校准与门禁） | 姿态模式、`arm_drop_deg` 与 `clavicle_drop_deg` 必须按当前模型原生臂角与肩斜度实测传入；`adjust_clavicle_pivots_for_short_lever` 与 `rebalance_clavicle_weight_to_spine4` 首次在实模启用须重点加测肩窝/衣领近景 |
| [dev/shared/lib/verify_8in1.py](../../../dev/shared/lib/verify_8in1.py) | 跨角色通用原子验包原语：`verify_vvd_bytes`、`verify_vpk_integrity`（GBK `<= 60B` + CRC32 + 零旧 VTX/PCF）、`verify_addon_metadata`（UTF-8 无 BOM + JPEG `SOF0`）、`verify_vgui_entries`、`verify_materials_reachable`、`verify_split_isolation` | 新工程按需组合上述原子原语并叠加角色专属断言，禁用底部旧工程兼容入口 |
| [dev/shared/lib/mesh_smd_kit.py](../../../dev/shared/lib/mesh_smd_kit.py) | P1 3P 网格/权重/SMD/VTA/QC 通用原语：`euler_to_mat`、`mat_to_euler`、`mat_to_quat`、`dqs_blend`、`truncate_and_norm_links`、`smooth_weight_cliffs`（支持 `strict_prefix_only=True` 与 `forbidden_bones` 阻断裙摆平滑反向传染腿权）、`unify_coincident_weights`、`write_skeleton_smd_lines`、`write_bodypart_smd`、`write_vta`、`write_definebones_qci`、`filter_and_normalize_anim_smd`、`sync_qc_templates_and_anims`、`write_3p_qc`（59 官控 + 22 帧 VTA + 官模级干净闭颌门控） | 仅封装导出格式与通用数学；源资产解析、材质分类、骨骼名映射、裙/胸权重策略、口腔退让与挂点坐标由各角色 `p1_build_3p.py` 按源模实测传参 |
| [dev/shared/lib/material_vtf_kit.py](../../../dev/shared/lib/material_vtf_kit.py) | P1/P6 贴图与材质通用原语：`srgb_to_linear`、`linear_to_srgb`、`bleed_transparent_rgb`、`pad_uv_opaque`、`downsample_alpha_weighted`、`build_mipmap_chain`、`write_vtf_72_rgba8888`、`write_vtf_72_rgba8888_multiframe`、`write_vmt_vlg`、`make_radial_gradient`、`check_baseline_jpeg`、`build_vgui_set_and_cover`（强制 10 级 Alpha 加权 Mipmap + `0x200C` + `$nolod 1`）、`audit_materials_dir`、`audit_game_materials_baseline` | 贴图通道映射、图集排布、色调/异色瞳/Lightwarp 曲线、透明分级阈值与特殊 Proxies 由各角色 `p1_build_materials.py` / `p6_build_vgui_audit.py` 按模传参 |
| [dev/shared/lib/view_arms_kit.py](../../../dev/shared/lib/view_arms_kit.py) | P5 1P 手模通用几何与权重原语：`build_finger_frame`、`forearm_wrist_blend`（§6.3 腕部防反撬对称曲线）、`eval_tps`、`smooth_hand_palm_finger_weights`、**`fix_interdigital_webbing_weights`（§3.1 正式标配：四指指蹼背腹分层抗拉伸回锚 + 虎口 `F0-F1` 跨指污染清零回补 `Hand`）**、`smooth_wrist_weights_topo`、**`cap_shoulder_open_loops`（§2 正式标配：零延展原肩口微拱封堵，100% 纯 `UpperArm`，保留 `extend_shoulder_domes_to_x` 供历史工程兼容）**、`verify_compiled_1p_arms`，以及 §7.2 测试项原语 `subdivide_hand_loop_crease_preserving`（裸手 1 级折痕保形 Loop 细分 + Taubin 平滑） | 源臂/袖提取边界、材质名（如 `skin`/`body`）、掌宽比例、独立指甲识别、宽袖水密或分层选型、§7 纤手/光滑测试项选用与 1P 专属图集策略由各角色 `p5_build_1p_arms.py` 按模传参 |
| [dev/shared/lib/jiggle_z_align_kit.py](../../../dev/shared/lib/jiggle_z_align_kit.py) | 通用物理骨数学/备份/质心/SMD/QCI/仿真与门禁原语：`euler_to_mat`、`mat_to_euler`、`min_rot_between`、`compute_jiggle_z_aligned_rot`（子骨/叶骨质心 `+Z` 对齐）、`sync_pre_p4_backup`、`collect_bone_vertex_centroids`、`parse_smd_skeleton`、`rewrite_smd_skeleton`、`rewrite_smd_skeleton_hp`、`write_definebones_qci`、`build_jigglebone_qci_text`、`sim_chain_verify`、`verify_jiggle_single_bone_stability`、`inspect_compiled_jiggle_flags`、`measure_static_vvd_drift` | 每根物理骨的段长、刚度、阻尼、限角与链分组必须按具体发长/裙型/饰品实测定制并传入；叶骨严禁套用固定轴轮换 |
| [dev/shared/lib/pack_pipeline_kit.py](../../../dev/shared/lib/pack_pipeline_kit.py) | P2/P7 通用编译、门禁与安全封包原语：`sha256_file`、`snapshot_file_state`、`compile_qc_nekomdl`、`eval_mdl_flex_rules`、`verify_compiled_3p_mdl`、`verify_tpose_and_phy_constraints`、`build_addoninfo_text`、`pack_vpk_ascii_safe`、`extract_and_verify_vpk_crc`、`verify_readonly_sources_and_game_addons` | 各角色通过参数传入期望骨数、`proctype` 计数与目标 VPK 路径；不替角色决定发布版本号或交付文案 |
| [dev/shared/lib/qa_render_kit.py](../../../dev/shared/lib/qa_render_kit.py) | 独立自包含 Source 1 编译态 Blender 5.x 渲染与拼图底座（零历史工程依赖，宿主机/Blender 双环境可用）：`decode_vtf_raw`、`parse_vmt_kv`、`resolve_vmt`、`stitch_grid`、`smd_euler_to_quat`、`AnimDecoder`、`decode_viewmodel_anim_world`、`parse_vrd_file`、`evaluate_vrd_helpers`、`connect_dx_normal_map`、`load_vtf_to_bpy_image`（支持多帧回调）、`make_blender_material`、`CompiledModel`、`reset_scene`、`aim_camera`、`aim_camera_fov`、`add_ground_grid`、`add_studio_fill`、`build_sim_pose`、`build_hand_tester_open` | 仅封装编译态资产加载、DX 法线翻转与基础布光；各角色 `qa_helper.py` 仅做极薄包装（如自定义多帧表情/透明材质规则），各阶段机位与姿势由 `p2/p3/p5/p6/p7_render_*.py` 按角色身高/卖点定制 |
| [dev/shared/lib/build_sequence_qci.py](../../../dev/shared/lib/build_sequence_qci.py) | 方案 A2 序列母脚本 + Gate 8 校验函数 `parse_mdl_vm_fast`、`DancePackVfs`、`verify_dance_pack_gate8` | 自包含读取 `dev/shared/sequences/animation_zoey.qci` |
| [dev/shared/lib/bill_deathpose_kit.py](../../../dev/shared/lib/bill_deathpose_kit.py) | 比尔牺牲静态尸体（`namvet_deathpose.mdl`）跨角色通用库：`load_bind_skeleton_world`、`assert_bind_skeleton_matches_meshes`（强制验 `proportions.smd`）、`make_vrded_arm_rot`（纯单轴屈肘+VRD旋前）、`make_relaxed_fingers_rot`、`get_default_sitting_pose`、`build_deathpose_smds`（支持参数 FK 与 `custom_delta_w` 外部/Blender 摆姿）、`make_deathpose_qc_text`、`assert_deathpose_qc_gates`、`compile_deathpose_qc`、`verify_deathpose_mdl`、`render_deathpose_qa_suite`（6 宫格+自动对焦 10 英寸手部微距） | **底座通用、姿势逐模分析**：公共库负责防拉伸/防错轴/编译/门禁/微距审图，但默认预设按 0° T-Pose 标定，**严禁不经分析直接硬套**；每个新角色须先实测源模臂角（A-Pose 必扣静止角）、腿臂比例、服饰/裙/发/尾二级骨及 VTA 帧权重后在 `single/p5b_build_bill_deathpose.py` 定制传参 |
| [dev/shared/qc_templates/](../../../dev/shared/qc_templates/) | `zoey_official_68_ref.smd`、`survivor_teenangst_physics.smd`、**`arms_bonemerge_59.qci`（新模 1P 标配）**、`attachment/hbox/bonemerge/poseparameter/ikchain/ikautoplaylock.qci` | 新工程 1P 统一用 **`arms_bonemerge_59.qci`**；`attachment.qci` 仅作标准基线起手模板，**严禁不经实测直接照搬硬编码坐标**，各模须实测腰/背/腿/头挂点 |
| [dev/shared/sequences/](../../../dev/shared/sequences/) & [dev/shared/materials/](../../../dev/shared/materials/) | 方案 A2 8 份角色序列 QCI + 2 份 `_light` QCI + 动画 SMD；`lightwarp_anime.vtf` / `lightwarp_anime_skin.vtf` | 只读母版；`tpose`/`custom_apose` 须在工程本地 QCI 副本打布娃娃限位补丁 |
| `tools/` 核心套件 | [foot_ik_kit.py](../../../tools/foot_ik_kit.py)（双骨隔离足 IK + 1:1 Source 仿真器 `ModRigSim` + `verify_compiled_foot_ik_mdl` + `export_posed_obj_by_material`）、[skirt_vrd_tuner.py](../../../tools/skirt_vrd_tuner.py)（`load_proportions_world`、`zero_skirt_root_rotations_in_smds`、`measure_skirt_rest_geometry` 静姿裙倾角/净空前置实测、`build_forearm_pronation_vrd_lines`、`build_forward_fold_skirt_vrd_block`、`build_1d_bspline_skirt_vrd_block` 含静姿零泄漏断言与 `extra_anchor_shifts`、**`solve_standing_locomotion_corridor_shields` 全 32 组站立走跑 SO(3) 三链方向投影零位移走廊护盾求解**、`verify_all_skirt_and_foot_vrd_zero_neg_w`、**`audit_skirt_16dir_locomotion_smoothness` 16 方向站立走跑防死区单帧暴起硬门禁**、`audit_skirt_thigh_penetration` 13 姿编译态 3D 裙-腿穿模与零腿权离线硬门禁）、[vrd_sim/server.py](../../../tools/vrd_sim/server.py)（Three.js 交互 VRD/物理调参器） | 强角色专属预处理（如共面拆槽 `split_sided_faces`、内裤防穿模退化向量 `sanitize_outward`、贴身衣穿模扫描与大腿运动学核验）仍应结合源模材质/UV/体型在各自工程脚本中按需实现与微调 |

---

## 3. 统一工程架构、脚本命名与执行流水线

> [!IMPORTANT]
> **新建工程统一命名规范**（历史旧工程只读不动，后续新建工程一律遵循）：单一工程目录 **`dev/<char>/`**（禁用 `*_remake` 后缀、禁止拆成单人与 `*_8in1` 两个目录），脚本统一按 **`scripts/single/`（`p0_`~`p7_` 严格顺序）+ `scripts/pack8/`（`s1_`~`s3_` 清晰分阶段）** 组织，成品统一发布到 `build/<角色名>/<版本号>/`。
> **版本号铁律**：试作/单人实机调优版本统一仅用 **`beta<数字>`**（如 `beta1`、`beta2`，不加版本号前缀），**正式定型版统一从 `1.0.0` 开始**（不带 `v` 前缀，永不覆写旧版本号）。

```text
dev/<char>/
  references/             orig_src(解析缓存)、orig_tex(源贴图只读副本)、SHA-256 基线
  source/                 shared/(bp_*.smd, *.vta, ref.smd, proportions.smd, DefineBones/jigglebone/*.qci, *.vrd, deathpose/)、qc/
  scripts/
    single/               config.py, qa_helper.py, p0_setup_assets.py, p1_build_3p.py, p1_build_materials.py,
                          p2_compile_base.py, p3_build_vrd.py, p4_build_jiggle.py, p5_build_1p_arms.py,
                          p5b_build_bill_deathpose.py, p6_render_vgui.py, p6_build_vgui_audit.py, p7_pack_and_verify.py, p7_render_qa.py
    pack8/                config.py, s1_build_and_pack.py, s2_verify_and_publish.py, s3_render_vpk_qa.py
  qa/                     编译日志、二进制门禁 JSON、关键视觉终审图
  (临时目录 game_base/ game_vrd/ game_remake/ build/ rollback/ 仅在构建与精修期存在)
```

### 3.1 单人实机母版构建（`P0 → P7`，强制串行，过门禁留快照再推进）

1. **P0（`single/p0_setup_assets.py`）**：校验工具链，纯 Python 直读 PMX（或 `Source2Viewer-CLI` 解包 CS2 / Blender 提取 FBX）落盘至 `references/`，锁死源资产只读基线。
2. **P1（`single/p1_build_3p.py` + `single/p1_build_materials.py`）**：
   - 排清源资产暗雷 → 立项选定姿态模式（`tpose` / `custom_apose` / `zoey_apose`）→ 按 **02 手册** 执行 `Pelvis_Y` 对齐 + 直立两段式脊柱（`Spine2` 零权）+ 按服装选型躯干权重；
   - 126–128 骨 Zoey 骨架嫁接（全骨 `prop_dq == 0.00°`、非 Zoey 骨零 Delta、**开建默认即调用 `rig_pose_kit.align_weapon_bones_to_hands()` 完成全 11 根武器骨含 `L_weapon_bone` 握拳口袋校准** + `rig_pose_kit.adapt_physics_smd()` + `diagnose_standing_rig()` 体检）；
   - **开建即按 01 手册第 3.2 节基于含外套/裙摆/背包的外表面轮廓定制 31 个标准挂点 `attachment.qci`**（腰背腿头 + 3/4/5 槽挂身防埋衣 + 必填 `weapon_bone`/`L_weapon_bone` 双武器挂点）；
   - 零减面分块与共点权重统一 → 口腔退让 + 59 官控 22 帧 VTA → 贴身衣/内裤防穿模 → 材质与 VTF 管线。
3. **P2（`single/p2_compile_base.py`）**：NekoMDL 2.3.0 编译 `game_base/` → 验骨数/序列/`31` 挂点/16-bit 分块安全/`diagnose_melee_weapon_grip()` 全 15 种官方近战+枪械+3/4/5 槽手持贴合门禁/9 宫格视觉审图（首编即挂载官方 `w_eq_*` 与典型近战核验腰背挂身不埋衣且武器掌心握持不悬空）。
4. **P3（`single/p3_build_vrd.py`）**：
   - 前臂旋前 + **足部 IK 先检鞋型**（仅高跟鞋/显著跟差鞋启用 29-trigger 双骨隔离足 IK；非高跟仅鞋底加厚的厚底/平底鞋无需足 IK，仅 P1 整体抬高接地即可）；
   - 有裙角色先跑 `measure_skirt_rest_geometry()` 实测静姿裙倾角与大腿净空（区分直筒贴身短裙 vs 大蓬裙，严禁跨裙型照搬掀角），再做护裙根骨归零与零泄漏护裙 VRD（无裙/裤装角色跳过护裙 VRD）；
   - 编译 `game_vrd/` → 过 71 动画 `NO_ALIGN max_neg_w == 0` + **`audit_skirt_16dir_locomotion_smoothness()` 全 16 方向站立走跑防死区暴起硬门禁** + **`audit_skirt_thigh_penetration()` 13 姿编译态 3D 裙-腿穿模硬门禁** + 站立与多蹲姿（42"~46" 高机位红腿近景）对照渲染。
5. **P4（`single/p4_build_jiggle.py`）**：备份纯净 P3 骨架 → 物理骨局部 `+Z` 无损对齐（叶骨按顶点质心对齐）→ 锁长 `0x0031`（及可选双层串联胸骨 `0x0071`）+ 60/20 FPS 仿真 → 编译 `game_remake/` 3P + `_light` → 静姿 VVD 漂移 `< 5e-4"`。
6. **P5（`single/p5_build_1p_arms.py`）**：
   - 用 `rig_pose_kit.load_official_59_arms_zup()` 和 `arms_bonemerge_59.qci` 建立标准手模，逐节对齐指骨并做远端四指 2D TPS；
   - **腕部默认按 §6.3 防反撬标准配重，并一步到位调用 `view_arms_kit.fix_interdigital_webbing_weights()`** 完成四指指蹼背腹分层抗拉伸回锚 + 虎口 `F0-F1` 跨指污染清零回补 `Hand`（根治 Hand Tester 外展拉伸连带拽起指根皮肤与虎口折痕）；
   - **袖身按 §4.1 独立选型**，保留原有连续随转和分层防扭/§7.4 测试项两种做法；**纤手微调与消除线条偏硬光滑细分仍归属 04 手册 §7 测试项按需选用**；
   - **采用零延展原肩口微拱封堵**（调用 `view_arms_kit.cap_shoulder_open_loops`，仅顺原自然肩口闭环微拱 `+0.24"` 堵死开放空洞，不向内横折延展，锚定真实不透明有效 UV 防 `$alphatest` 镂空，100% 纯 `UpperArm`）、零禁用骨和 `idle 0x0` 无 `loop`；编译后按 §6.4 检查左右腕切片、Hand Tester 五指极限外展/紧握拳/极限掌屈动作及 91° FOV 持枪动作。
7. **P6（`single/p6_render_vgui.py` + `single/p6_build_vgui_audit.py`）**：编译态 3P 按**纯透明超近景大头占比标准**（HUD 聚焦人脸核心、严禁因塞全长耳/高头饰拉远镜头）渲染 512 VGUI + `256×256` Baseline RGB `addonimage.jpg` + 材质双向可达审计。
8. **P7（`single/p7_pack_and_verify.py` + `single/p7_render_qa.py`）**：ASCII 暂存封包中文 VPK → 直接从成品 VPK 解包跑全量二进制总审（有裙角色须复过 `audit_skirt_thigh_penetration()` 3D 穿模硬门禁）与成品九宫格渲染 → 单人实机定型。

### 3.2 1 转 8 全角色套件装配（同工程 `scripts/pack8/`，严禁重跑 `p1_build_3p` / `p5_build_1p_arms`）

- **前置资产（1 转 8 标配，公共底座 + 逐模定制）**：先按 **06 手册第 3.3 节** 对当前角色完成四项逐模分析（T-Pose/A-Pose 静止臂角、臀脚齐平与手腿净空比例、服饰/裙/长发/尾二级骨、VTA 表情帧权重），再在工程薄封装 `single/p5b_build_bill_deathpose.py` 中调用公共库 `dev/shared/lib/bill_deathpose_kit.py`（强制校验 `proportions.smd` 绑定、纯单轴屈肘 + VRD 旋前，或用 `custom_delta_w` 注入 Blender 交互摆姿）烘焙静态 SMD 至 `source/shared/deathpose/`，并过全身 6 宫格 + 10 英寸手臂/手指微距 4 宫格验收。
- **`pack8/s1_build_and_pack.py`**：冻结单人母版只读 SHA-256 → 同步 `source/shared/` 与方案 A2 10 份序列 QCI（`tpose`/`custom_apose` 对本地 8 份角色 QCI 补丁布娃娃肩限位）→ 骨名子集门禁 & `_light` 过场动画归一化 → **38 次 NekoMDL 2.3.0 编译**（8 分包独立 stage 共 19 模型 + 1 整合包 19 模型；其中比尔尸体 `namvet_deathpose.mdl` **仅编译打入 `Bill` 独立分包与含比尔的全 8 人整合包**，其余 7 分包严格不含）→ 24 组 VGUI + 元数据 → ASCII 暂存封包 9 个中文 VPK。
- **`pack8/s2_verify_and_publish.py`**：直接从全部 9 个成品 VPK 解包跑完 10 道硬门禁（含比尔尸体静态模型专项门禁与其余 7 分包零泄漏断言），全部 PASS 后发布到 `build/<角色名>/<版本号>/`。
- **`pack8/s3_render_vpk_qa.py`**：直接从发布态 VPK 解包渲染 16 宫格总览图 + 4 宫格比尔尸体成品 VPK 对照图（含双手微距特写，验 `<prefix>_bill` 与 `<prefix>_all` 材质零紫黑），**必须通过图像查看工具亲眼核验生成的 PNG**。

### 3.3 局部返工最小联动路由表（防漏跑覆盖或遗漏下游）

> [!IMPORTANT]
> **改前先出游戏内等价预览图（降本提效铁律）**：每当用户提出修改、修穿模或调优需求时，**动手改脚本或重编译前，先通过 Blender MCP 工具**（如 `agy-blender` 或其他 Blender MCP；未配置时改用 Blender CLI 离线脚本，见 [examples/README.md](./examples/README.md)）直读当前编译态模型并经 `foot_ik_kit.ModRigSim.eval_pose_full()`（叠加 `proportions + IK + VRD`）**输出游戏内等价预览图确认问题位置与修复方向**，显著降低盲改试错与反复打包进游戏的修复成本。

| 局部改动点 | 最小必跑步骤（按顺序） | 重点联动提醒 |
| :--- | :--- | :--- |
| **仅调材质 VMT / VTF** | `p1_build_materials` → `p6_build_vgui_audit` → `p7_pack_and_verify` →（若已 1 转 8）`pack8/s1..s3` | 1P 复用 3P 贴图，改 VTF 路径须双向审计 |
| **仅调面部 QC 嘴部规则（不动网格/贴图）** | 更新 `p1_build_3p.write_3p_qc` → 同步重写并编译 `survivor_teenangst.qc` + `_light.qc` → `pack8/s1..s2`（若出轻量版再跑 `build_lite_textures`） | 无需重跑建模/VRD/物理/1P/VGUI；编译后须直接反编译 `.mdl` 验字节码与 Zoey/Louis/Rochelle 闭颌及 48 音素无损 |
| **仅调物理骨参数（不动骨位）** | `p4_build_jiggle` → **`p5_build_1p_arms` → `p6_build_vgui_audit`** → `p7_pack_and_verify` →（若已 1 转 8）`pack8/s1..s3` | **经典联动坑**：若 P4 重建 `game_remake/materials`，会清掉 1P VMT 与 P6 VGUI，故必补 P5+P6 |
| **仅调护裙/足 IK VRD** | `p3_build_vrd` → **先清 `rollback/pre_p4_jiggle/`** → `p4_build_jiggle` → `p5_build_1p_arms` → `p6_build_vgui_audit` → `p7_pack_and_verify` + `p7_render_qa` | **致命暗坑**：改动 P1/P3 骨架后若未删除旧 `rollback/pre_p4_jiggle/`，P4 幂等还原逻辑会把旧带 Bug 骨架静默覆盖回去！ |
| **仅修 1P 手模** | `p5_build_1p_arms` → `p6_build_vgui_audit` → `p7_pack_and_verify` + `p7_render_qa` →（若已 1 转 8）`pack8/s1..s3` | 按 04 手册 §6 复核腕部权重、极限掌屈与 91° FOV（含冻结锁骨第三方武器）。袖纹或穿腕按 §4.1 从成品复测 |
| **仅调腰/背/腿挂点或第三人称武器手持位置** | 备份 `proportions.smd` / `bp_*.smd` / `DefineBones.qci` / `attachment.qci` → 同步修 `p1_build_3p.py` 与挂点/11 武器骨（**仅原位替换 11 行武器骨、保持其余非武器骨逐字不动且不动 `ref.smd`，实现 `0.00000000"` 零 VVD 漂移**）→ 挂点断言 `29→31` 并重编 3P `.mdl`（及 1 转 8 的 3P + `_light`，有轻量版再跑 `build_lite_textures.py`）→ 跑 `diagnose_melee_weapon_grip()` + 近战/3~5 槽实拍审图 + `p7`/`pack8` 全门禁 | 11 根武器骨严格 0 权重、0 VRD、0 物理骨，无需重跑网格/VRD/物理/1P/VGUI；严禁遗漏 `L_weapon_bone` 与双武器挂点，且严禁整表重导 `DefineBones.qci` 引入非武器骨微漂 |
| **补做 02 站姿扶正 / 改 3P 骨架或网格** | `p1_build_3p`（清 `pre_p4_jiggle/`）→ `p2` → `p3` → `p4` → `p5` → `p6` → `p7` 全链路 → `pack8/s1..s3` | 历史成品增量扶正时**严禁顺手覆盖既有 `L/R_Clavicle` 旋转**，并同步刷新 `_light` 动画归一化 |
| **仅调比尔尸体姿势/表情** | `p5b_build_bill_deathpose`（全身 6 宫格 + 10 英寸手部微距终审）→ `pack8/s1..s3` | 必须读取真实 `proportions.smd` 绑定骨架（严禁 `ref.smd`），且仅进入 Bill 分包与整合包 |
| **仅升序列（方案 A2）或版本号** | `pack8/s1_build_and_pack` → `s2_verify_and_publish` → `s3_render_vpk_qa` | 无需重跑 `single/`；必须过 Gate 8 `616/616` |

---

## 4. 按阶段渐进参考手册（进入对应阶段前只读一份）

| 阶段 | 手册 | 覆盖范围 |
| :--- | :--- | :--- |
| **P0–P2** | [01-3p-skeleton-mesh-face.md](./references/01-3p-skeleton-mesh-face.md) | 3P 源资产解包、128 骨骨架、QC 标准头、31 挂点与 11 武器骨、零减面分块、面部 VTA 与贴身衣/内裤防穿模 |
| **P1 标配** | [02-spine-align-and-torso-weights.md](./references/02-spine-align-and-torso-weights.md) | 站姿扶正、直立两段式脊柱 / `Pelvis_Y` 对齐与躯干权重选型 |
| **P3–P4** | [03-vrd-footik-jiggle.md](./references/03-vrd-footik-jiggle.md) | VRD 程序矫正、按鞋型判别的双骨隔离足部 IK、丝滑裙摆（含 13 姿 3D 穿模门禁）与 Jigglebone 物理骨 |
| **P5** | [04-1p-view-arms.md](./references/04-1p-view-arms.md) | 1P 手模：§1–5 骨架、指根、**四指指蹼与虎口抗拉伸（§3.1 标配）**、袖型与视野；§6 腕部防反撬实现与验收；§7 纤手调形、光滑细分与宽袖水密清零 `Forearm` 测试项修复（Provisional） |
| **P1 / P6** | [05-materials-vgui-particles.md](./references/05-materials-vgui-particles.md) | 纯 `VertexLitGeneric` / 混合 PBR 材质、透明防闪、体积分档、512 VGUI（含完整 Mipmap 链防串图）与可选 PCF 粒子 |
| **Pack8 / QA** | [06-8in1-sequences-qa.md](./references/06-8in1-sequences-qa.md) | 1 转 8 零重叠分包、比尔牺牲静态尸体、方案 A2 序列与 616 跳舞包对齐、原子门禁与实机 QA |
| **等价预览示例** | [examples/README.md](./examples/README.md) | 开箱即用的 3P 站姿/武器/挂点、44" 高机位红腿护裙、面部 Flex 字节码口型、1P 91° FOV/腕部与 Blender MCP 持久化交互预览脚本 |

---

## 5. 最终交付 10 道离线硬门禁速查（任一不通过严禁交付）

1. **Gate 1 · VPK 完整、纯净与文件名红线**
   - VPK 文件名 **`<= 60` GBK 字节**（防引擎 `char[64]` 截断）；
   - 逐条目 CRC32 + `vpk.exe l` 一致；零 `.dx80.vtx` / `.sw.vtx`；零前置包无 `.pcf` 与 `particles_manifest.txt`。

2. **Gate 2 · 元数据与封面**
   - `addoninfo.txt` UTF-8 无 BOM；固定 `addonSteamAppID 550`、`addonContent_Survivor 1`、省略 `addontagline`；`addonauthor` 填写**当前执行制作的 AI 模型名称**（不写死固定值）；
   - **`addontitle` 只写 `<角色名>替换<目标>`**（如 `XX替换佐伊` / `XX替换全8人`），**`addonDescription` 只写 `<角色名>替换<目标>`（可按需附加版权说明）**，严禁写入版本号、技术参数等其他无关内容；
   - `addonimage.jpg` 为 `256×256` Baseline RGB JPEG（`SOF0=True, SOF2=False`）。

3. **Gate 3 · 3P 核心指标、站姿与全近战手持体检**
   - **骨架与 QC**：骨骼 `<= 128`；QC 含 `$DiscardVertexAnimationNormals` 与 `$mostlyopaque`；全骨 `prop_dq <= 0.05°`（理论 `0.00°`，`tpose`/`custom_apose` 验 `.phy` 对称上臂限位）；`Spine2` 零权；接地 `z_min ≈ 0.02"`；非 Zoey 骨零 Delta `< 1e-5"`；
   - **站姿体检**：`diagnose_standing_rig()` 无 `[HIGH]` 告警（参考：`Calm_Pan |Hd-PelX| <= 0.80"`、`R/L <= 3.2x`、`Stand_Rifle R_Valg <= 23.0°`、`WalkN_Rifle L_max <= 1.10"`、`Pelvis` 居中误差 `≈ 0`）；
   - **全武器握持与 31 挂点**：**`diagnose_melee_weapon_grip()` 零 `[HIGH]` 告警**（全部 11 根武器骨含 `L_weapon_bone` 齐全零权零旋转、`weapon_bone`/`L_weapon_bone` 握拳口袋残留误差 `<= 0.15"`、31 挂点齐全且必含 `weapon_bone`/`L_weapon_bone`、全 15 种官方近战 + 步枪/手枪 + 3/4/5 槽手持物品实测贴合）；**腰/背/腿/头挂点已按当前模型含外套/裙摆/背包的外表面轮廓实测定制**（3/4/5 槽未手持挂点 `molotov`/`grenade`/`medkit`/`pills` 与 `pistol` 贴合腰背不悬肋、不埋厚衣/背包、`survivor_light` 前向朝向正确）；
   - **网格、权重与面部**：单 StripGroup 顶数 `< 65,535` 且 `max(idx) < numVerts`（VTX 16-bit 顶点寻址硬上限，静态 Mesh 无固定面数硬限）；`coincident_diff_w == 0`；裙摆断崖 `cliffs(L1>=1.2) == 0`；内裤 8 姿 `min_sd > 0`；`mouth=1` + 59 官控（`jaw_drop@42`）+ 22 帧纯净 VTA + 官模级干净闭颌门控（见 01 手册第 5 节）；口腔闭嘴净距 `>= 0.30"`。

4. **Gate 4 · 序列与群服跳舞包（Gate 8）**
   - 方案 A2 零 `zoey_clones`、0 重名、0 坏 autolayer；L4D2 四人 `0` 男骨；
   - **实编译 `.mdl` 全 8 人 `616/616` 真实舞蹈 0 偏移 + 日常 `ACT_*` 0 撞车**。

5. **Gate 5 · 足部 IK & 护裙 VRD**
   - **先检鞋型**：非高跟仅鞋底加厚（厚底/平底鞋）仅整体抬高接地、无需做足 IK 修复；高跟鞋启用 29-trigger 双骨隔离足 IK；
   - 全部已启用的足 IK /（有裙时）护裙归零 VRD 遍历 71 动画 `NO_ALIGN max_neg_w == 0.0000`；站立接地误差 `0.0000°` 且 7 姿接地无陷地无翘尖；
   - **有裙角色硬门禁**：纯裙顶点 `Thigh/Calf` 残留权重 `== 0`、B-Spline 绑定静姿泄漏 `<= 0.60°`、编译态与 VPK 解包态均须通过 `skirt_vrd_tuner.audit_skirt_16dir_locomotion_smoothness()` 全 16 方向站立走跑防死区暴起硬门禁（`min_ws >= 0.20`，防横移/斜跑单帧暴起）与 `skirt_vrd_tuner.audit_skirt_thigh_penetration()` 13 姿 3D 裙-腿穿模硬门禁。

6. **Gate 6 · 物理骨 & 倒地修复**
   - 全部物理骨局部 `+Z` 对齐 `min(Z·dir) > 0.999999`（叶骨按顶点质心对齐）、锁长 `flags == 0x0031`（可选双层胸骨 base 为 `0x0071`）、禁用 `pitch_constraint`；
   - 60/20 FPS 仿真零炸骨；VVD 漂移 `< 5e-4"`；写入 `ikautoplaylock "rfoot"/"lfoot" 0 1` + Pelvis 居中。

7. **Gate 7 · 过场 `_light` 与比尔尸体模型**
   - Zoey 与 Francis 分包及整合包均含 `_light`（11 序列、骨长归一化、`diff_w == 0`）；
   - **比尔牺牲静态尸体 `models/survivors/namvet/namvet_deathpose.mdl` 仅打入 Bill 独立分包与全 8 人整合包**（其余 7 分包严格 0 泄漏），1 骨 `static_prop`、`STATIC_PROP (0x10)`、无 `.phy`、单序列 `ref`、0 新增贴图、贴墙 `x>=0`、落地 `z>=0`、`diff_w == 0`，且通过 10 英寸手臂/手指微距审图。

8. **Gate 8 · 1P 手模硬指标**
   - 新模基于标准 **Z-up 原生 59 官骨**（偏差 `< 1e-3°`，可选追加 `+N` 锁长 `0x0031` 物理骨，仅前 59 官骨写 `$bonemerge`）、`idle` 标志 `0x0`（无 `loop`）、`diff_w == 0`、`Clavicle/Spine/Neck/Pelvis/thumbroot == 0`；
   - **原肩口零延展微拱封堵**（保留自然上臂/袖口切口轮廓、不向内横折延展、`0` 开放边、锚定不透明有效 UV、100% 纯 `UpperArm`）；**四指指蹼背腹分层回锚 + 虎口 `F0-F1` 零跨指污染**（Hand Tester 五指极限外展不连带拽起指根皮肤、握拳手背无凹坑）；
   - 30 指节居中 `<= 0.15"`、左右腕 VVD 切片与屈腕回放通过（04 手册 §6.4）、91° FOV（含冻结锁骨第三方武器）`near_screen_occluders == 0`。

9. **Gate 9 · 材质与 VGUI 双向审计**
   - 3P 材质 `<= 32` 槽且全带 `$nodecal 1`；零前置包 `0` PBR / `0` NekoToon（若使用 `NekoToon` 须显式写 `"$Outline" "0"` 防隐式屏幕空间描边远景变粗）；0 孤立 VTF / 0 缺失 VTF；1P 复用 3P 贴图（`0` 冗余大 VTF）；
   - 512 VGUI VTF 7.2 Clamp（推荐全三张均用纯透明 8-bit Alpha **`0x200C`** + 12 轮 RGB 扩边，兼容 `0x000C`），**必须含完整 Alpha 加权 Mipmap 链（`mips == floor(log2(max(w,h)))+1`，512 必为 10 级，严禁手写 `mips=1` 触发 Source 1 复用缓冲串图）且 VGUI VMT 必带 `"$nolod" "1"`**；
   - HUD/大厅符合**纯透明超近景大头占比标准**（头宽占 `85%~95%`、人脸核心占 `55%~70%`），倒地立绘符合**实机 `@Idle_Incap` 水平背影标准**（经 `ModRigSim` 1:1 渲染、头左裙右、宽占 `80%~92%`、`0` 裁切）。

10. **Gate 10 · 隔离度与实拍终审**
    - 8 个独立分包（除 `addoninfo.txt`/`addonimage.jpg` 及可选一致粒子白名单外）28 对两两交集严格为 `[]`；
    - 有裙角色在 P3 须通过 42"~46" 高机位俯视“亮红大腿 + 原色裙”多蹲姿近景（含 `Calm_Pan` + `Rifle/Pistol/Shotgun_Crouching` + `CrouchWalk`）视觉验收；
    - 从成品 VPK 直接解包渲染 9/16 宫格（动画回放经 `foot_ik_kit.ModRigSim.eval_pose_full()` 叠加 `proportions+IK+VRD`，含手部测试动作与红皮白裤穿模检查）肉眼逐项通过。
