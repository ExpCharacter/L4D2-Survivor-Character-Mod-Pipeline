[← 上一篇：04 · 1P 第一人称手模](./04-1p-view-arms.md) | [返回主指南](../SKILL.md) | [下一篇：06 · 1 转 8、比尔尸体与 QA →](./06-8in1-sequences-qa.md)

# 05 · 材质管线、透明防闪、体积分档、512 VGUI 与可选 PCF 粒子

本手册覆盖 **P1（`single/p1_build_materials.py`）与 P6（`single/p6_render_vgui.py` / `single/p6_build_vgui_audit.py`）**。

**本章目录**：[1. 材质技术路线选择](#1-材质技术路线选择默认零前置纯-vertexlitgeneric) · [2. 材质槽压缩、透明分级与共面消闪](#2-材质槽压缩透明分级al-叠壳与共面消闪) · [3. 防黑边与 VTF 编码分档](#3-贴图防黑边与-vtf-编码分档含-32-bit-显存内存预算考量) · [4. 512 规格 VGUI 与封面标准](#4-512-规格-vgui-与-addonimagejpg-标准) · [5. 可选 PCF 2 粒子移植](#5-可选pcf-2-粒子系统移植铁律仅含特效角色)

---

## 1. 材质技术路线选择（默认零前置纯 `VertexLitGeneric`）

### 1.1 路线 A（首选默认）：纯 `VertexLitGeneric` 零前置无损方案

适用绝大多数 PMX / FBX / 二次元 CS2 模型（0 PBR / 0 NekoToon / 0 NekoShader / 0 粒子清单冲突，即装即用）：

- **受光材质通用参数**：
  - `"$halflambert" "1"` + 二次元卡通渐变 `lightwarp_anime_skin.vtf`（皮肤/脸） / `lightwarp_anime.vtf`（衣料/头发，直接复用 [dev/shared/materials](../../../../dev/shared/materials)）；高阶精修可细分脸/皮肤/衣料/头发 3~4 条独立 `256×16` Lightwarp 色带；
  - **Source 1 渲染防呆**：在 `VertexLitGeneric` 中开启 `"$phong" "1"` 会让引擎忽略 `$halflambert 1`，**必须同时配置 `"$lightwarptexture"`** 才能保持柔和二次元漫反射过渡（切忌在无 Lightwarp 材质上同时开 `$phong 1` 与 `$halflambert 1` 导致硬阴影阴阳脸）；
  - 温和 `"$phong" "1"`、`"$phongfresnelranges" "[1 0.1 0.1]"`、`"$phongexponent" "1.0"~"5"`、`"$phongboost" "0.02"~"0.04"`（极低 boost 激活 Lightwarp 色阶而不泛油光；金属/漆皮件再按需抬高）；
  - 暗房防灰脸统一微托底：`"EmissiveBlend"` 系列（`"$EmissiveBlendEnabled" "1"`、`"$EmissiveBlendStrength" "0.010"~"0.030"`、`"$EmissiveBlendTexture" "vgui/white"`、`"$EmissiveBlendFlowTexture" "vgui/white"`）——**仅用于不透明材质**！
  - **`Patch` 母版继承架构（可选，推荐 `>= 10` 材质槽或多风格切换包）**：建 1 份 `base.vmt` 定义通用卡通光影基调，各部件 VMT 通过 `Patch { include "materials/<ns>/base.vmt" insert/replace { ... } }` 仅覆写 `$basetexture` 与差异项；
  - **全 3P 材质强制带 `"$nodecal" "1"`**：顶点数 `>= 65,536` 的高模缺 `$nodecal 1` 极易触发受击血斑破面或崩溃，且可防血迹污染二次元面部。
- **眼部独立受光与电筒防泛白**：
  - 拆出独立 `eye.vmt`（或 `eye_emissive.vtf`），在线性光空间合成遮罩：眉毛/睫毛严格 `0.0`，瞳孔核 `0.02~0.04`，眼白微托底 `0.065`（防暗图发青灰），虹膜 `0.10~0.42`（高光点 `0.55~0.85`），兼顾暗房有神与手电筒直射不过曝；
  - 眼高光（`eye_hl`）与描边壳走 `UnlitGeneric`。

### 1.2 路线 B（仅明确需要 CS2 金属/镜面 PBR 时）：混合 PBR 方案 A（需 NekoShader 前置）

- **切忌全员纯 PBR**：纯 PBR 漫反射在 `N·L <= 0` 硬截断，白天强侧光下脸部会出现 6:1 阴阳脸；
- **正确混搭**：**3P/1P 皮肤与脸部坚持 `VertexLitGeneric (Half-Lambert + lightwarp_anime_skin)`** 并配与 PBR 衣料等值的 `$EmissiveBlendStrength "0.030"`（根治黑夜“衣亮脸黑”）；衣料/金属/头发/翅膀走 NekoShader `PBR`（`$emissiontint "[0.030 0.030 0.030]"`）；描边与眼高光走 `UnlitGeneric`；并在 `使用说明.txt` 写明依赖 NekoShader。

> [!WARNING]
> **`NekoToon` 远景线条变粗踩坑排雷（`game_shader_generic_neko.dll` 反汇编实锤）**：若个别部位使用 `NekoToon`，虽然其参数表把 `$OUTLINE` 标为 `'0'`，但 `CNekoToon::OnInitShaderParams` 在 VMT **未显式声明**时会强行设 `$Outline = 1`（并启用默认 `$OutlineThickness "0.05"` + **`$OutlineFixedThickness "1"` 屏幕空间固定像素宽、无透视缩小** + 纯黑 `[0 0 0]`），导致近景正常、稍微走远后下巴/嘴巴/发束边缘线条明显变粗发黑（同函数还会将未声明的 `$RimLight` 强行置 `1`）。不需要描边时**必须显式写 `"$Outline" "0"`**（脸/眉/眼同步显式写 `"$RimLight" "0"`）；若确需描边须设 `"$OutlineFixedThickness" "0"` 并调细厚度。

---

## 2. 材质槽压缩、透明分级、AL 叠壳与共面消闪

> [!TIP]
> **交互排查捷径**：P0/P6 排查材质透明分布、共面叠面与法线翻转时，若当前环境已配置 **Blender MCP**，可优先借助交互检测（统计各贴图透明占比、检出同/反向共面三角、直观看法线朝向与 EEVEE 透明排序）；未配置时使用 Blender CLI 离线脚本统计与渲染即可。

1. **严守 Source 1 `<= 32` 材质槽上限**：
   - 将数十个纯色材质合并为 `256×256` 调色板 VTF、全不透明小饰品合并为 `1024×512` 图集（每格留 `10px` 边缘复制防 Mipmap 渗色），确保拆出 `*_sided` 后 3P 总材质槽 `<= 32`。
2. **透明模式分级（按真实 UV 覆盖区统计 Alpha 直方图，严禁拍脑袋）**：
   - **实体表面** → 不透明 `VertexLitGeneric`（无用 Alpha 置 255）；
   - **镂空花边 / 蕾丝 / 发梢 / 必须写深度的边** → `"$alphatest" "1"` + `"$allowalphatocoverage" "1"`；阈值按真实 UV Alpha 直方图切点设定（普通镂空 `0.50`，精细蕾丝约 `0.60`，严禁把实布裙身设为 `$translucent` 导致透腿透背景）；
   - **真半透明薄纱 / 玻璃 / 精灵翅膀** → `"$translucent" "1"` + `"$nocull" "1"`，**严禁同时开 `$EmissiveBlendEnabled`**（触发多 Pass 深度错乱），独立放进末尾 BodyPart 并按**由内到外**排序，且 QC 必带 `$mostlyopaque`。
3. **AL 自发光叠壳差异化吸收**：
   - 剔除 100% 共面 AL 叠壳后：**不透明件**保留独立 `*_emissive.vtf` 驱动 `$EmissiveBlendEnabled 1`；**真半透明件**离线以 Alpha-Over 将 AL 金纹烘焙并适度增亮进 `$basetexture`，维持纯 `$translucent 1` 单 Pass。
4. **共面与薄壁自动拆槽（消除营灯绿光 Z-fighting 闪面）**：
   - 对同槽共坐标反向面及近共面薄壁（距离 `<= 0.025"`、法线点积 `< -0.7`）在角色 P1 脚本中实现共面拆槽（`split_sided_faces`）：配对主槽关 `$nocull`，拆出的单层/背面槽 `*_sided` 按需设 `$nocull`；
   - **致命红线**：拆槽仅用于布料/头发/金属，**严禁触碰反转法线外描边壳（`outline_*`）、`body`、`face`、`wings`**，否则描边单面剔除失效变成实心黑壳！

---

## 3. 贴图防黑边与 VTF 编码分档（含 32-bit 显存/内存预算考量）

- **UV Island Padding & Alpha Bleeding**（直接调用公共库 [material_vtf_kit.py](../../../../dev/shared/lib/material_vtf_kit.py) 中的 `pad_uv_opaque`、`bleed_transparent_rgb`、`write_vtf_72_rgba8888`、`write_vtf_72_rgba8888_multiframe`、`write_vmt_vlg`）：
  - 实心带 UV 贴图写 VTF 前执行 **40 轮 8-邻域 UV 岛外扩边（Padding）**（岛内 100% 原像素不动），根治远距 Mipmap 黑/灰缝；
  - 透明/镂空贴图先执行 **8~12 轮透明区 RGB 扩边**（绝不动任何 `alpha > 0` 像素），再用 **Alpha 加权降采样**生成 Mipmap 链。
- **VTF 编码双档按需选配（兼顾画质与 L4D2 32-bit 内存安全）**：
  - **风险提示**：L4D2 为 **32 位客户端**（可用内存天花板约 `3.5 GB`）；实测全无损 RGBA8888 整合包体积普遍在 **`172 ~ 306 MB`**（单张 2048 RGBA8888 含 Mipmap 约 `21.3 MB`）。若同局混装 4~8 个不同角色的 200+ MB 无损分包叠加高模三方图，易触发切图 OOM 闪退。
  - **极致画质档**（单角色自用/追求绝对零色带）：模型贴图与 VGUI 统一输出 **无损 `VTF 7.2 BGRA8888 / RGBA8888`** + LANCZOS Mipmap；
  - **推荐均衡/轻量档**（多角色混装、公开发布或贴图多且大时强烈推荐）：**人脸、眼部、细渐变区、Lightwarp 与 VGUI 保持无损 `RGBA8888 / BGR888`**，其余服装、头发与配件大贴图改用 **`DXT5`（含透明通道）或 `DXT1`（纯不透明）**，肉眼几乎无画质损失而包体可立减 **60% ~ 75%**（压至 `40 ~ 90 MB`）。
    - **压缩与画质校验排雷**（在角色轻量贴图构建脚本 `build_lite_textures.py` 中落实）：大图 DXT1/DXT5 压缩优先调用 SourceIO 内置 **`VTFLib 1.3.1`（`OptionDXTQuality=2`）**（避免 `etcpak.compress_bc1` 在 2048 大图偶发 `MemoryError`）；且 `VTFLib.ImageConvertToRGBA8888` 软件解码缺少 5/6-bit 位复制会导致画质校验虚偏暗，离线 4 重验收须用 **`texture2ddecoder.decode_bc1/bc3`（GPU 硬件级精确位复制）** 计算 PSNR/法线角误差并辅以官方 `bin/vtf2tga.exe` 往返验证。
  - 复用的 `lightwarp_anime*.vtf`（VTF 7.3）在审计脚本中单独白名单放行。
- **双向可达与零孤立门禁**：直接调用公共库 `verify_8in1.verify_materials_reachable()`（内置 `vgui/white.vtf` 等引擎内置贴图白名单），硬断言 **`0` 缺失 VTF、`0` 孤立 VTF、`0` 缺 `$nodecal 1`**，并核对全部 SMD 三角形材质名均有同名 `.vmt`。

---

## 4. 512 规格 VGUI 与 `addonimage.jpg` 标准

### 4.1 资产规格总表与 Mipmap 防串图红线

| 资产 | 分辨率 | VTF 版本 / Flags / 通道 | 关键处理 |
| :--- | :---: | :--- | :--- |
| **HUD 头像 (`s_panel_*`)** | `512×512` | VTF 7.2 RGBA8888，Clamp+Alpha **`0x200C`**（兼容 `0x000C`），**完整 10 级 Mipmap** | **推荐纯透明超近景大头特写**（`1024×1024` 超采样、头宽占 `85%~95%`、底边贴切脖圈/领结上沿、纯透明无底框 + **12 轮 RGB 扩边**消黑圈，通配原版与各类无框美化 HUD）；仅用户明确要求方形底图时才叠渐变底 (`0x000C`) |
| **大厅选人 (`select_*` / `s_panel_lobby_*`)** | `512×512` | VTF 7.2 RGBA8888，Clamp+Alpha **`0x200C`**（兼容 `0x000C`），**完整 10 级 Mipmap** | 同风格纯透明超近景肖像（略退保留完整领结/头饰与呆毛 + 12 轮 RGB 扩边），与 HUD 保持统一通透质感 |
| **倒地立绘 (`s_panel_*_incap`)** | `512×256` | VTF 7.2 RGBA8888，Clamp+Alpha **`0x200C`**，**完整 10 级 Mipmap** | **实机倒地动作 (`@Idle_Incap`) 水平背影**（经 `foot_ik_kit.ModRigSim` 1:1 解算实机倒地动作，头在左、露背/裙摆/尾部/鞋跟向右水平舒展，`1280×640` 超采样 0 裁切、纯透明底 + **12 轮 RGB 扩边**去黑圈） |
| **AI 抠图透明 PNG 排雷** | — | — | AI 去背图常有 `alpha=1..10` 残留底噪与面部 `alpha=252` 透底，写 VTF 前须底噪归零 + 主体拉满 255 + 预乘 Alpha 缩放 |
| **模组封面 (`addonimage.jpg`)** | `256×256` | **Baseline RGB JPEG** | JPEG 不支持 Alpha，将透明大厅肖像合成在柔和径向渐变底上输出 `progressive=False`（`verify_8in1.verify_addon_metadata()` 校验 **`SOF0=True` 且 `SOF2=False`**），否则游戏列表黑图；放 VPK 根目录 |

> [!WARNING]
> **致命排雷（实战教训）：VGUI 严禁写入 `mips=1`，必须含完整 Mipmap 链 + VMT `$nolod 1`**
> - **底层成因**：Source 1 PC 端 `CVTFTexture::Unserialize()` / `LoadImageData()` 固定按分辨率分配完整 Mipmap 链大小的全局复用缓冲 `GetScratchVTFTexture()`（**不清零**）；当磁盘 VTF 仅写入 `header.numMipLevels == 1` 时，引擎循环直接跳过 `Mip 1..9` 仅覆写 `Mip 0 (512×512)` 并将整条 10 级链上传显存。实机左下角血条（约 `64×64`）采样 `Mip 3/4` 时会直接显示上一批已加载角色头像残留在缓冲里的像素（串成其他角色头像），而离线预览和 `vtf2tga.exe` 只读 `Mip 0` 无法肉眼察觉；
> - **标志位防错**：`0x200C = CLAMP_S (0x4) | CLAMP_T (0x8) | EIGHTBITALPHA (0x2000)`，**不含** `NOMIP (0x100)` 或 `NOLOD (0x200)`；
> - **硬性做法**：P6 与 Pack8 一律直接复用公共库 [material_vtf_kit.py](../../../../dev/shared/lib/material_vtf_kit.py) 的 `build_vgui_set_and_cover()` / `write_vtf_72_rgba8888(..., clamp=True, keep_alpha=has_alpha, no_mip=False)` 生成完整 Alpha 加权 10 级 Mipmap（**严禁另写精简单级 VTF 编码器**），VGUI `.vmt` 必带 `"$nolod" "1"`，并由公共门禁 `verify_8in1.verify_vgui_entries()` 与 `material_vtf_kit.audit_game_materials_baseline()` 自动硬断言 `mips == max(w, h).bit_length()` 与双向材质可达。

### 4.2 纯透明超近景大头占比标准与渲染适配

- **纯透明超近景大头占比标准（现行首选默认，彻底告别死板方形底块与五官过小）**：
  - **核心原则**：L4D2 左下角血条 HUD 头像框在实机仅约 `64×64` 像素，且大量玩家使用无框/半透明美化 HUD；**带不透明方形底板的头像易形成突兀贴纸感，拉远镜头又会让五官糊成一团**。首选 **纯透明 8-bit Alpha (`0x200C`) 超近景大头抠像**（`1024×1024` 超采样 + `12` 轮 `bleed_transparent_rgb` 消黑圈，兼容公共库 `verify_vgui_entries` 的 `(flags & 0x000C) == 0x000C` 校验）。
  - **HUD 头像 (`s_panel_*`, `512×512`, `0x200C`)**：超近景大头特写，相机动态锚定编译态 `eye_z = float(m3p.mdl.header.eye_position[2])`（参考基准：距脸约 `18"~21"`、`lens ≈ 55~58mm`、平视微歪头 `2°~3°`、柔和正面奶白双灯控光保腮红不惨白）；**整颗头部与发饰宽占画幅 `85%~95%`、人脸核心占 `55%~70%`**，底部贴齐脖圈/领结上沿不拖大截肩膀，完整保留呆毛/头饰轮廓，在 `84×84` 实机缩略下五官与眼神依然清澈锐利。
  - **倒地立绘 (`s_panel_*_incap`, `512×256`, 「实机倒地水平背影」黄金标准)**：
    - **核心做法（天然跨角色通用、零走光、零手工摆姿僵硬）**：直接调用 `foot_ik_kit.ModRigSim.eval_pose_full(anim_lib, "@Idle_Incap", frame=0, use_ik=True, strict_no_align=True)` 1:1 加载 L4D2 游戏内真实实机倒地姿态（自动叠加 `proportions + Foot IK + 护裙 VRD`），将相机摆在**角色背侧水平略高位**（使头部在画幅左侧、背部服饰/蝴蝶结/绑带与裙摆/饰件向右水平舒展、鞋跟在最右），清晰呈现角色背部与服饰轮廓；
    - **严禁再用正立居中大头贴**：正立居中大头贴（宽度仅 ~40%）在 `2:1` 横幅里两侧大片留白，且下半脸极易被游戏倒地血条挡住；
    - **纯透明超采样零裁切铁律**：纯透明无硬黑框（通配原版 HUD 与各类第三方美化 HUD），先以 **`1280×640` 超采样透明渲染并硬断言 4 边 0 像素裁切**（有效占宽约 `80%~92%`、占高约 `88%~94%`），再紧凑裁切 LANCZOS 居中下采样至 `512×256` 并经 12 轮 `bleed_transparent_rgb` 消黑圈（若某角色用户明确偏好正面/斜侧求救卧姿，可改用手工 FK 或 Blender 摆姿替代）。
  - **大厅选人 (`select_*`, `512×512`, `0x200C`) & 封面 (`addonimage.jpg`, `256×256`)**：同样采用纯透明超近景大头肖像（相机较 HUD 略退 ~14% 让胸前领结/徽章完整入画）；`addonimage.jpg` 仅在导出 JPEG 时叠加柔和径向渐变底板。
- **T-Pose / `Pelvis_Y` 对齐下的 VGUI 渲染适配（`single/p6_render_vgui.py`）**：
  1. `tpose`/`custom_apose` 静姿双臂张开，渲染肖像前须按 `POSE_MODE` 将左右 `UpperArm` 绕局部 `Y`（左右反号）自然下垂约 `68°` 并前收 `12°`；
  2. 完成 02 标配 `Pelvis_Y` 对齐或缩放身高后，相机位置与目标点须动态同步 `pel_y = m3p.rest_local["ValveBiped.Bip01_Pelvis"][0].y` 与编译态 `eye_z = m3p.mdl.header.eye_position[2]`，严禁写死 `Y=0` 或静态身高导致近景脸部偏移裁切。

---

## 5. 可选：PCF 2 粒子系统移植铁律（仅含特效角色）

无特效角色**绝不携带 `particles_manifest.txt`**（防与玩家其他粒子 Mod 冲突）。必须移植粒子时：

1. **`datamodel.py` 4 字节颜色修复**：`tools/lib/datamodel.py` 的 `Color.tobytes()` 会错打包成 16 字节 `iiii`（Source 1 PCF 2 要求 4 字节 `4B`），须在脚本内存级 Monkey-Patch 为 `struct.pack("4B", ...)`，写出后立即 `datamodel.load` 读回校验。
2. **Manifest 完整性**：从官方 `update/pak01_dir.vpk` 完整复制 63 行 `particles_manifest.txt`，仅在末尾追加 1 行自定义 `.pcf`。
3. **1 转 8 粒子共享白名单**：`particles_manifest.txt`、`.pcf`、`materials/particle/<ns>/*` 在整合包与 8 分包中必须 **SHA-256 逐字节相同**，并传入 `verify_8in1.verify_split_isolation(..., shared_whitelist=...)`。
