# L4D2 Survivor Character Mod Pipeline

面向 **Left 4 Dead 2（求生之路 2）生还者角色 Mod** 的标准化全流程 **Agent Skill**、跨角色公共 Python 底座、核心自研工具与 5 套互补示例工程脚本集合，覆盖从 **PMX / VRM / FBX / CS2 VMDL / `.blend`** 到 Source 1 **单人母版（`P0 → P7`）** 与 **1 转 8 完整套件（`s1 → s3`）** 的全链路自动化构建与离线二进制验收。

> [!CAUTION]
> **版权与合规声明（使用前必读）**：本仓库**不包含任何第三方角色模型的网格、贴图、音频或成品 VPK**，仅提供开源自动化脚本、纯文本配置模板与工程文档。使用本流程制作或转换角色 Mod 时，**必须自行合法获取源资产并严格遵守原作者的许可协议与借物条款**；凡标注「仅限个人自用 / 禁止二次配布 / 禁止改造再分发（如 `CC BY-ND`）/ 禁止商用 / 禁止暴力场景」的模型，严禁公开发布、上传创意工坊或二次分发。详见 [版权合规与免责声明](#版权合规与免责声明)。

---

## 核心特性

- **渐进披露式 Agent Skill**：1 份主指南（[SKILL.md](./.agents/skills/l4d2-character-mod-pipeline/SKILL.md)）+ 6 篇按阶段拆分的参考手册，兼容 Antigravity 及遵循 Agent Skills 规范的 AI 编程助手自动发现与按需加载。
- **三轨并行骨架与站姿扶正**：支持 `tpose`、`custom_apose`、`zoey_apose` 三模式数学等价切换，内置 `Pelvis_Y` 对齐、直立两段式脊柱（`Spine2` 零权）、平肩防耸肩几何压肩、全 11 武器骨掌心对齐与 31 标准挂点校验。
- **程序骨、足部 IK 与物理动力学**：高跟鞋 29-trigger 双骨隔离足 IK、反半球物理免疫护裙 VRD、13 姿编译态 3D 裙-腿穿模离线硬门禁、物理骨局部 `+Z` 质心无损对齐与 60/20 FPS 离线仿真，并内置 Three.js 实时可视化调参器（[tools/vrd_sim](./tools/vrd_sim)）。
- **1P 第一人称手模标准管线**：基于标准 Z-up 原生 59 官骨，集成远端四指 2D TPS、四指指蹼背腹分层抗拉伸与虎口隔离、腕部防反撬曲线、91° FOV 肩穹顶防断臂/防第三方冻结锁骨遮挡。
- **1 转 8 零重叠分包与 10 道离线硬门禁**：方案 A2 零克隆序列（群服 616 跳舞包零偏移 Gate 8）、比尔牺牲静态尸体（`namvet_deathpose.mdl`）通用库与定向分包隔离、512 VGUI 完整 Mipmap 防串图审计、全链路从成品 VPK 解包的 10 道二进制硬门禁。

> [!NOTE]
> **适用范围说明**：本仓库聚焦于 L4D2 标准环境下的生还者角色 Mod 制作与 1 转 8 打包流程。由于暂无 **L4N、Skeeto** 等其他第三方平台或扩展框架的使用需求，本仓库不包含上述平台的额外专属功能与制作流程；如有相关需求，可基于现有模块化底座自行扩展添加。

---

## 版权合规与免责声明

在使用本仓库中的文档、公共底座或示例工程脚本前，请严格遵守以下准则：

1. **严格遵守源模型版权与配布规则**
   - 任何源模型（MMD / PMX、VRoid / VRM、VRChat / Unity / FBX、游戏提取资源、商业或同人资产）的著作权均归原作者及原版权方所有。
   - 制作 Mod 前必须核查源资产附带的 `ReadMe`、`Credits`、VRM 元数据或发布页授权条款（包括但不限于 `CC BY-ND`、VN3 License、Booth / 模之屋 / 配布页规定）。
   - 对于明确标注**「仅限自用」「禁止二配」「禁止再分发衍生作品」「禁止用于暴力/血腥游戏」**的资产，仅可在法律与原协议允许范围内作个人本地测试学习，**严禁公开发布、打包共享或上传至 Steam 创意工坊等公开平台**。
   - 若原作者允许公开发布且要求署名（Attribution），必须在 `addoninfo.txt` 及附带说明文档中规范标注原作者与借物表。
2. **非官方声明**
   - 本项目为社区开源技术流程与工具脚本集合，与 Valve Corporation 及 Left 4 Dead 2 官方无任何隶属或授权关系。使用者需自行承担使用本工具处理第三方资产所产生的全部法律与版权责任。

---

## 仓库结构

```text
.
├── .agents/skills/l4d2-character-mod-pipeline/   # Agent Skill 主指南、6 篇阶段手册与通用等价预览脚本
│   ├── SKILL.md
│   ├── examples/                                 # 通用游戏内等价预览脚本示例（3P/护裙/面部Flex/1P/Blender MCP）
│   └── references/
│       ├── 01-3p-skeleton-mesh-face.md           # P0-P2：解包、128 骨骨架、QC/31 挂点、分块、VTA 与防穿模
│       ├── 02-spine-align-and-torso-weights.md   # P1 标配：站姿扶正、直立两段脊柱、Pelvis_Y 与躯干权重
│       ├── 03-vrd-footik-jiggle.md               # P3-P4：足部 IK、护裙 VRD、13 姿 3D 门禁与 Jigglebone
│       ├── 04-1p-view-arms.md                    # P5：1P 59 官骨、指蹼/虎口、腕部防反撬、91° FOV 与测试项
│       ├── 05-materials-vgui-particles.md        # P1/P6：纯 VLG / 混合 PBR、透明防闪、DXT 分档、512 VGUI 与 PCF
│       └── 06-8in1-sequences-qa.md               # 1 转 8 分包、方案 A2、比尔尸体、原子门禁与实机 QA
├── dev/
│   ├── shared/                                   # 跨角色只读公共底座
│   │   ├── lib/                                  # 12 个通用 Python 工具库（骨架/网格/贴图/手模/物理/验包/渲染/比尔尸体等）
│   │   ├── qc_templates/                         # 官方 68 骨基线、物理碰撞体与 59 骨 1P bonemerge 等模板
│   │   ├── sequences/                            # 方案 A2 10 份序列 QCI 与过场 _light 动画 SMD
│   │   └── materials/                            # 通用二次元 Lightwarp VTF
│   ├── noel/                                     # 示例 1：VRM 直读 + 单人母版 + 最新全套标配
│   ├── miredo/                                   # 示例 2：FBX + 1 转 8 + 比尔尸体 + 满配标杆
│   ├── tushan_xiaoyu_orig/                       # 示例 3：PMX 直读 + 1 转 8 + 64 骨精简前臂 + 0x0071 双层胸骨
│   ├── alf/                                      # 示例 4：.blend + 混合 PBR + 1 转 8 + 比尔尸体 + 轻量 DXT 压缩管线
│   └── luotianyi/                                # 示例 5：PMX 三层大蓬裙 + 精灵大翅膀 + 1P 腕垂丝带物理骨 + 1 转 8
├── plugins/
│   └── agy-blender/                              # 可选：Blender MCP 桥接插件（仅作示例，可改用其他 Blender MCP 工具）
├── tools/
│   ├── foot_ik_kit.py                            # 双骨隔离足 IK 与 1:1 Source 仿真器 ModRigSim
│   ├── skirt_vrd_tuner.py                        # 护裙根骨归零、B-Spline VRD 生成与 13 姿 3D 穿模离线门禁
│   └── vrd_sim/                                  # Three.js 交互式 VRD / Jigglebone 实时调参器
├── .gitignore
├── LICENSE
└── README.md
```

---

## 示例工程矩阵

以下 5 套示例工程仅收录纯 Python 脚本与纯文本 QC/QCI/VRD 配置，覆盖不同源资产格式与进阶技术路线，可供查阅与对照复用（运行任一工程前均需自行准备对应合法源资产并通过环境变量指定路径）：

| 示例工程                         | 源格式             | 交付形态                      | 核心示范要点                                                                                     | 源码入口                                                               |
|:---------------------------- |:---------------:|:-------------------------:|:------------------------------------------------------------------------------------------ |:------------------------------------------------------------------ |
| **`dev/noel`**               | VRM 0.x         | `single` 单人母版             | 纯 Python GLB 直读、T-Pose、11 武器骨、护裙 3D 穿模门禁、1P 指蹼回锚 + Loop 细分、常驻眼镜、纯 `VertexLitGeneric`       | [dev/noel/scripts/single](./dev/noel/scripts/single)               |
| **`dev/miredo`**             | FBX             | `single` + `pack8` + 比尔尸体 | Blender 后台一次性提取 FBX、1 转 8 完整套件、比尔牺牲静态尸体、11 武器骨、护裙 3D 门禁、1P 指蹼/细分、半透明灯笼袖                    | [dev/miredo/scripts](./dev/miredo/scripts)                         |
| **`dev/tushan_xiaoyu_orig`** | PMX             | `single` + `pack8`        | 纯 Python PMX 直读、64 官骨精简前臂（128 骨满编）、`0x0071` 双层串联物理胸骨、23° 压肩、1P 65 骨大袖物理骨                   | [dev/tushan_xiaoyu_orig/scripts](./dev/tushan_xiaoyu_orig/scripts) |
| **`dev/alf`**                | `.blend` + JSON | `single` + `pack8` + 比尔尸体 | 混合 PBR（NekoShader PBR + VLG 脸部）、`build_lite_textures.py` DXT1/DXT5 轻量压缩与 GPU 硬件级 PSNR 实拍对比 | [dev/alf/scripts](./dev/alf/scripts)                               |
| **`dev/luotianyi`**          | PMX             | `single` + `pack8`        | 三层大蓬裙归零 VRD + 下游物理骨协同、精灵大翅膀与悬空浮蝶、1P 腕垂丝带物理骨、AL 自发光叠壳差异化吸收                                  | [dev/luotianyi/scripts](./dev/luotianyi/scripts)                   |

---

## 环境与外部工具准备

为保持仓库轻量并避免分发第三方二进制程序，下列外部工具需由使用者自行获取并放置于对应路径或通过环境变量配置：

| 依赖项               | 预期放置路径 / 环境变量                                                                            | 用途说明                                                 |
|:----------------- |:---------------------------------------------------------------------------------------- |:---------------------------------------------------- |
| **Python 3.12+**  | `tools/python/python.exe`（或自配含 `numpy`、`Pillow` 的环境；可选 `texture2ddecoder` / `datamodel`） | 网格/权重构建、VTF/VGUI 编码、离线二进制门禁与拼图                       |
| **NekoMDL 2.3.0** | `tools/nekomdl-v2.3.0/nekomdl.exe`                                                       | Source 1 模型编译（唯一推荐版本，支持高面数 3P/1P/VTA）                |
| **SourceIO**      | `tools/_sourceio/`                                                                       | 离线解析编译态 `.mdl` / `.vvd` / `.dx90.vtx` / `.vtf` 与 VPK |
| **Blender 5.x**   | 环境变量 `BLENDER_EXE`（默认自动探测 `PATH` 与常见 Steam 库目录）                                          | FBX/`.blend` 提取、512 VGUI 渲染与编译态多宫格视觉 QA              |
| **Left 4 Dead 2** | 环境变量 `L4D2_ROOT`（默认自动探测常见 Steam 库目录）                                                     | 提供官方 `bin/vpk.exe` 与官方生还者/武器参照资产                     |
| **Blender MCP（可选）** | [plugins/agy-blender](./plugins/agy-blender)（**仅作示例**，也可使用其他 Blender MCP 工具） | P0/单点交互排雷可选加速（查材质 Alpha、共面闪面、法线与多角度预览）；未配置时可完全用 Blender CLI 离线脚本替代 |
| **可选辅助工具**        | `tools/source2viewer/`、`tools/crowbar/`、`tools/hlmvplusplus/`                            | 仅解包 CS2 `.vmdl_c` 或人工检视模型时按需准备                       |

在 Windows PowerShell 中按需覆盖路径示例：

```powershell
$env:BLENDER_EXE = "D:\SteamLibrary\steamapps\common\Blender\blender.exe"
$env:L4D2_ROOT   = "D:\SteamLibrary\steamapps\common\Left 4 Dead 2"

# 若复现示例工程（需自行合法获取对应源资产）：
$env:NOEL_SRC_ZIP = "D:\path\to\NoelLapislazuliVer1.12.zip"
```

---

## 快速开始

### 1. 作为 Agent Skill 使用

- **直接作为工作区打开**：克隆本仓库后在 Antigravity（或其他支持 `.agents/skills/` 发现机制的 Agent IDE）中打开仓库根目录，Agent 会自动发现 `l4d2-character-mod-pipeline` Skill，并在制作/精修/1 转 8 打包 L4D2 生还者角色 Mod 时按需加载主指南与对应阶段手册。
- **迁移至其他项目**：若仅引入 Skill 与公共底座，建议一并保留 `.agents/skills/l4d2-character-mod-pipeline/`、`dev/shared/` 与 `tools/`，以维持文档内相对链接与脚本公共库的完整可用。
- **模型建议**：由于全流程涉及 3D 骨架/权重推演、多视角视觉审图与多阶段脚本编排，**建议使用 Gemini 或 ChatGPT 等高性能模型**驱动本 Skill，以获得更稳定的制作与修复效果。

### 2. 启动交互式 VRD / 物理骨调参器

```powershell
python tools/vrd_sim/server.py
```

在浏览器打开本地服务地址，即可加载编译态 `.mdl` 在 Three.js 视口中实时预览并调节护裙 VRD 触发角与 Jigglebone 刚度/阻尼参数。

### 3. 按阶段查阅工程手册

- 总控指南与 10 道离线硬门禁：[SKILL.md](./.agents/skills/l4d2-character-mod-pipeline/SKILL.md)
- P0–P2 骨架、31 挂点与面部：[01-3p-skeleton-mesh-face.md](./.agents/skills/l4d2-character-mod-pipeline/references/01-3p-skeleton-mesh-face.md)
- P1 站姿扶正与躯干权重：[02-spine-align-and-torso-weights.md](./.agents/skills/l4d2-character-mod-pipeline/references/02-spine-align-and-torso-weights.md)
- P3–P4 VRD、足部 IK 与物理骨：[03-vrd-footik-jiggle.md](./.agents/skills/l4d2-character-mod-pipeline/references/03-vrd-footik-jiggle.md)
- P5 1P 第一人称手模：[04-1p-view-arms.md](./.agents/skills/l4d2-character-mod-pipeline/references/04-1p-view-arms.md)
- P1/P6 材质、DXT 分档与 512 VGUI：[05-materials-vgui-particles.md](./.agents/skills/l4d2-character-mod-pipeline/references/05-materials-vgui-particles.md)
- 1 转 8 套件、比尔尸体与实机 QA：[06-8in1-sequences-qa.md](./.agents/skills/l4d2-character-mod-pipeline/references/06-8in1-sequences-qa.md)

---

## 安全与部署红线摘要

1. **源资产只读**：严禁修改原始模型压缩包/目录、公共只读底座（`dev/shared/`）及游戏官方文件。
2. **先备份再改**：任何重跑 VRD / 物理骨或覆写工程文件前，先备份至工程内 `rollback/`。
3. **成品验收前不碰游戏目录**：离线 10 道硬门禁与视觉终审未全部通过前，严禁写入 `left4dead2\addons\` 或 `addonlist.txt`。
4. **`addonlist.txt` 编码规范**：部署时确认游戏进程已退出，务必使用 **`gbk` / `gb18030` 无 BOM + `LF`** 读写 `addonlist.txt`（避免 UTF-8 覆写导致中文乱码与全部禁用 Mod 被误启用）。

---

## 许可协议（License）

本仓库原创脚本、工具、Agent Skill 文档与配置默认采用 **[MIT + NO CLAUDE License (MITNC-1.0)](./LICENSE)**（`LicenseRef-MITNC-1.0`）：

- 允许个人与社区自由使用、修改、分发，但明确排除 Anthropic / Claude（含其模型、爬虫与训练管线）使用。
- **权属范围说明**：
  - [plugins/agy-blender/addon/agy_blender_bridge.py](./plugins/agy-blender/addon/agy_blender_bridge.py) 因调用 Blender `bpy` API，依 Blender 许可规则单独遵循 **`GPL-3.0-or-later`**；
  - `tools/vrd_sim/static/vendor/` 下的 Three.js 组件沿用其原 **MIT License**；
  - `dev/shared/qc_templates/`、`dev/shared/sequences/` 中的 L4D2 游戏兼容模板及使用者自行导入的源模型资产各自归属原版权方，不受本文件二次授权。
