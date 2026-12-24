[← 返回主指南](../SKILL.md)

# 游戏内等价预览脚本示例集（改前先看图，降低修复成本）

当用户提出局部修改、修穿模、调挂点、调口型或修 1P 手模等需求时，**动手改脚本或重编译前，应优先通过 Blender MCP 工具（如 `agy-blender` 或其他 Blender MCP）或以下等价 CLI 预览脚本直接读取当前编译态 `.mdl/.vvd/.vtx` 渲染游戏内等价预览图**（自动经 `foot_ik_kit.ModRigSim.eval_pose_full()` 叠加 `a_proportions + Studio_SolveIK + 二进制 VRD`），先确认真实问题点再精准下手，避免盲改与反复进游戏试错。

---

## 1. 通用开箱即用预览脚本（跨任意角色目录与成品 VPK）

全部脚本均支持传入解包后的编译目录（如 `dev/<char>/game_remake`）或成品 `.vpk` 文件，支持通过 `--role` 指定任意 8 位生还者槽位（`zoey/bill/francis/louis/rochelle/nick/coach/ellis`），零单角色硬编码：

| 示例脚本 | 覆盖排查场景 | 典型命令 / 调用方式 |
| :--- | :--- | :--- |
| [`preview_3p_posture_and_weapons.py`](./preview_3p_posture_and_weapons.py) | 3P `Calm_Pan` 站姿、12° 扭腰、`WalkN_Rifle` 肩窝、`weapon_bone` / `L_weapon_bone` 近战掌心握持与 3/4/5 槽腰背挂点 | `python preview_3p_posture_and_weapons.py --input <dir_or_vpk> --role zoey --out <out_dir>` |
| [`preview_3p_skirt_and_foot_ik.py`](./preview_3p_skirt_and_foot_ik.py) | 44" 高机位亮红大腿多蹲姿（步枪/喷子/手枪蹲 + 蹲走）护裙 VRD 与侧面鞋底接地 | `python preview_3p_skirt_and_foot_ik.py --input <dir_or_vpk> --role zoey --skin-mats body,skin --out <out_dir>` |
| [`preview_3p_face_flex_phonemes.py`](./preview_3p_face_flex_phonemes.py) | 直接执行编译态 `.mdl` `flex_rules` 字节码：待机/轻度战斗闭颌、说话元音（`aa`/`ow`）与单眼眨眼防眼球穿皮 | `python preview_3p_face_flex_phonemes.py --input <dir_or_vpk> --role zoey --out <out_dir>` |
| [`preview_1p_arms_fov91_and_wrist.py`](./preview_1p_arms_fov91_and_wrist.py) | 1P 伸掌指蹼、握拳极限掌屈（§6.3 防反撬）与 91° 水平透视 FOV 多武器扫描 + 近屏遮挡计数 | `python preview_1p_arms_fov91_and_wrist.py --input <dir_or_vpk> --role zoey --out <out_dir>` |
| [`preview_blender_mcp_session.py`](./preview_blender_mcp_session.py) | 供 `agy-blender` 或其他 Blender MCP 工具在持久化会话中一次加载、秒切动作/Flex/红腿并用 `blender_see` 即时多角度出图 | 在 MCP `blender_do` 中 `import preview_blender_mcp_session` 后调用 `load_3p_context()` + `show_3p_pose()` |
| [`_preview_common.py`](./_preview_common.py) | 公共引导底座（自动探测工作区与 Blender CLI、VPK 自动临时解包、8 角色槽位映射与 `ModRigSim` 封装） | 由以上 5 个脚本内部复用 |

---

## 2. 示例工程中的进阶专题预览脚本速查

除上述通用脚本外，仓库已纳入的 5 套示例工程中也包含多份高阶专题预览脚本，可直接参考其构图与对比逻辑：

| 专题场景 | 示例脚本路径 |
| :--- | :--- |
| **1P 双风格对比 + 真实工坊 Hand Tester 回放** | [dev/miredo/scripts/single/p5_preview_render.py](../../../../dev/miredo/scripts/single/p5_preview_render.py) |
| **1P 8 宫格同机位 X 光 / 线框 / 极限弯腕旋腕曲肘对照** | [dev/alf/scripts/single/p5_render_1p_xray.py](../../../../dev/alf/scripts/single/p5_render_1p_xray.py) |
| **全无损 vs DXT 轻量版 GPU 硬件级 BC1/BC3 实拍 PSNR + 10× 残差对比** | [dev/alf/scripts/render_lite_compare.py](../../../../dev/alf/scripts/render_lite_compare.py) |
| **1 转 8 成品 VPK 16 宫格 + 比尔尸体 10 英寸双手微距终审** | [dev/miredo/scripts/pack8/s3_render_vpk_qa.py](../../../../dev/miredo/scripts/pack8/s3_render_vpk_qa.py) |
| **P4 物理骨与 `_light` 过场动画 6 宫格审图** | [dev/tushan_xiaoyu_orig/scripts/single/p4_render_jiggle_qa.py](../../../../dev/tushan_xiaoyu_orig/scripts/single/p4_render_jiggle_qa.py) |
