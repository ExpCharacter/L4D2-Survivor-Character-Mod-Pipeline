/**
 * L4D2 VRD & Jigglebone 实时飘动模拟器 — 主控应用
 */
import {
  DEG2RAD, RAD2DEG, clamp, vec3Norm,
  quatNorm, quatSlerp, quatAngleDeg, quatMul, quatToMat3,
  axisAngleToQuat, mat4Identity, mat4FromPosQuat, mat4Mul, mat4InvertRigid, mat4FromZRotPos,
  quatToEulerXYZDeg,
} from './math_source.js';
import {
  evalVrdRule, auditVrdRule, syncTriggerFromEulers, syncTriggerFromQuats,
  buildScaledVrdTriggers, generateManukaVrdTriggers, createCapturedTrigger,
} from './solver_vrd.js';
import {
  JiggleSolver,
  JIGGLE_IS_FLEXIBLE, JIGGLE_HAS_YAW_CONSTRAINT, JIGGLE_HAS_PITCH_CONSTRAINT,
  JIGGLE_HAS_ANGLE_CONSTRAINT, JIGGLE_HAS_LENGTH_CONSTRAINT,
} from './solver_jiggle.js';
import { SimViewport } from './viewport.js';

// =========================================================================
// 全局状态
// =========================================================================
const state = {
  workspaceModels: [],
  animCatalog: null,
  meta: null,                   // 当前加载的模型元数据
  origVrdRules: null,           // 出厂 VRD 深拷贝快照
  origJiggleRules: null,        // 出厂 Jiggle 深拷贝快照
  vrdByBone: new Map(),         // boneIndex -> 可编辑 VRD rule
  origVrdByBone: new Map(),     // boneIndex -> 原始 VRD rule
  jiggleByBone: new Map(),      // boneIndex -> 可编辑 Jiggle rule
  origJiggleByBone: new Map(),  // boneIndex -> 原始 Jiggle rule
  mirrorVrdMap: new Map(),      // boneIndex -> 镜像骨 boneIndex
  mirrorJigMap: new Map(),      // boneIndex -> 镜像骨 boneIndex
  invBindMats: [],              // Float64Array(16)[]

  // 动画数据
  anim: null,                   // { name, frameCount, boneCount, fps, defaultSpeed, frames: Float32Array }
  currentAnimId: 'a_RunN_Rifle',
  currentAnimFixedFrame: null,
  playing: true,
  playSpeed: 1.0,
  animTimeSec: 0.0,
  useIK: true,
  strictNoAlign: true,
  simFps: 60,

  // 虚拟世界移动与惯性测试状态
  targetMoveSpeed: 0.0,         // inch/s
  curMoveSpeed: 0.0,
  entityPos: [0, 0, 0],
  entityYaw: 0.0,
  turnRemaining: 0.0,           // 急转剩余弧度
  shakeTime: 0.0,               // 摇晃冲量剩余秒数
  windStrength: 0.0,

  // 选区与 UI 状态
  activeTab: 'vrd',
  vrdScope: 'all_skirt',
  selectedVrdBone: -1,
  vrdMirror: true,
  jiggleGroupKey: 'skirt_all',
  selectedJiggleBone: -1,
  jiggleMirror: true,
  syncYawPitch: true,

  // 实时诊断结果
  pelvisStandR3: [1, 0, 0, 0, 1, 0, 0, 0, 1],
  lastLocalQ: [],
  lastVrdEval: new Map(),       // boneIndex -> evalVrdRule output
  lastThighAngles: [0, 0],

  // A/B 快照对比
  snapshotA: null,
  snapshotB: null,

  // 导出缓存
  lastExportVrdText: '',
  lastExportJigText: '',
};

const jiggleSolver = new JiggleSolver();
let viewport = null;

// 预分配每帧求解复用缓冲（避免 60 FPS GC 抖动）
let bufLocalP = [];
let bufLocalQ = [];
let bufModelWorld = [];
let bufModelGoal = [];
let bufSkinFloat32 = new Float32Array(0);
const tmpMatLocal = new Float64Array(16);
const tmpMatGoalW = new Float64Array(16);
const tmpMatOutW = new Float64Array(16);
const tmpMatSkin = new Float64Array(16);
const tmpEntityMat = new Float64Array(16);
const tmpEntityInv = new Float64Array(16);

// =========================================================================
// 工具函数
// =========================================================================
const $ = (id) => document.getElementById(id);

function deepClone(obj) {
  return JSON.parse(JSON.stringify(obj));
}

let toastTimer = null;
function showToast(msg, duration = 2600) {
  const el = $('toast');
  el.textContent = msg;
  el.classList.remove('hidden');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.add('hidden'), duration);
}

function setLoading(visible, text = '正在加载...') {
  $('loadingText').textContent = text;
  $('loadingOverlay').classList.toggle('hidden', !visible);
}

async function apiJson(url, opts = {}) {
  const res = await fetch(url, opts);
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
  return data;
}

/** 几何位置镜像匹配：寻找在静止世界坐标上最接近 (-x, y, z) 的同类别对侧骨骼 */
function buildMirrorMap(rules, bones) {
  const map = new Map();
  for (const a of rules) {
    const pa = bones[a.boneIndex].restWorldPos;
    if (Math.abs(pa[0]) < 0.25) continue; // 正中骨无镜像
    let bestIdx = -1;
    let bestDist = 3.5; // 3.5 inch 容差
    for (const b of rules) {
      if (b.boneIndex === a.boneIndex) continue;
      if (a.category !== b.category) continue;
      if (a.depth !== undefined && b.depth !== undefined && a.depth !== b.depth) continue;
      const pb = bones[b.boneIndex].restWorldPos;
      if (pa[0] * pb[0] >= 0) continue; // 必须异侧
      const d = Math.hypot(pa[0] + pb[0], pa[1] - pb[1], pa[2] - pb[2]);
      if (d < bestDist) {
        bestDist = d;
        bestIdx = b.boneIndex;
      }
    }
    if (bestIdx >= 0) map.set(a.boneIndex, bestIdx);
  }
  return map;
}

// =========================================================================
// 初始化与数据加载
// =========================================================================
async function init() {
  viewport = new SimViewport($('viewportContainer'), {
    onBonePick: (bi) => handleViewportBonePick(bi),
  });

  bindGlobalEvents();
  bindVrdEvents();
  bindJiggleEvents();
  bindIoEvents();

  setLoading(true, '正在读取工作区模型与 L4D2 动作库...');
  try {
    const [mRes, aRes] = await Promise.all([
      apiJson('/api/models'),
      apiJson('/api/animations'),
    ]);
    state.workspaceModels = mRes.models || [];
    state.animCatalog = aRes;
    populateModelSelect();
    populateAnimSelect();

    if (state.workspaceModels.length > 0) {
      await loadWorkspaceModel(state.workspaceModels[0].key);
    } else {
      setLoading(false);
      showToast('未发现预设 VPK，请点击左上角「打开外部模型」加载');
    }
  } catch (err) {
    setLoading(false);
    showToast(`初始化失败：${err.message}`, 5000);
    console.error(err);
  }

  requestAnimationFrame(mainLoop);
}

function populateModelSelect() {
  const sel = $('modelSelect');
  sel.innerHTML = '';
  for (const m of state.workspaceModels) {
    const opt = document.createElement('option');
    opt.value = m.key;
    opt.textContent = m.title;
    sel.appendChild(opt);
  }
}

function populateAnimSelect() {
  const sel = $('animSelect');
  sel.innerHTML = '';
  for (const grp of state.animCatalog.curated) {
    const og = document.createElement('optgroup');
    og.label = grp.group;
    for (const it of grp.items) {
      const opt = document.createElement('option');
      opt.value = JSON.stringify({ id: it.id, frame: it.frame });
      opt.textContent = it.label;
      opt.title = it.desc || '';
      og.appendChild(opt);
    }
    sel.appendChild(og);
  }
  const dl = $('allAnimsList');
  dl.innerHTML = '';
  for (const name of state.animCatalog.all) {
    const opt = document.createElement('option');
    opt.value = name;
    dl.appendChild(opt);
  }
}

async function loadWorkspaceModel(key, mdlOverride = '') {
  setLoading(true, '正在解析 MDL / VVD / VTX 与骨骼数据...');
  try {
    const body = { key };
    if (mdlOverride) body.mdl = mdlOverride;
    const meta = await apiJson('/api/model/load', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    await activateLoadedModel(meta);
  } catch (err) {
    showToast(`加载模型失败：${err.message}`, 4500);
    console.error(err);
  } finally {
    setLoading(false);
  }
}

async function loadCustomModel(path, vrdPath = '', jigPath = '', mdlOverride = '') {
  setLoading(true, '正在加载外部模型...');
  try {
    const meta = await apiJson('/api/model/load', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ path, vrdPath, jigglePath: jigPath, mdl: mdlOverride }),
    });
    await activateLoadedModel(meta);
    $('customModal').classList.add('hidden');
  } catch (err) {
    showToast(`加载失败：${err.message}`, 4500);
  } finally {
    setLoading(false);
  }
}

async function activateLoadedModel(meta) {
  state.meta = meta;
  state.origVrdRules = deepClone(meta.vrdRules);
  state.origJiggleRules = deepClone(meta.jiggleRules);

  // 初始化状态映射
  state.vrdByBone.clear();
  state.origVrdByBone.clear();
  for (let i = 0; i < meta.vrdRules.length; i++) {
    const r = deepClone(meta.vrdRules[i]);
    state.vrdByBone.set(r.boneIndex, r);
    state.origVrdByBone.set(r.boneIndex, deepClone(meta.vrdRules[i]));
  }
  state.jiggleByBone.clear();
  state.origJiggleByBone.clear();
  for (let i = 0; i < meta.jiggleRules.length; i++) {
    const r = deepClone(meta.jiggleRules[i]);
    state.jiggleByBone.set(r.boneIndex, r);
    state.origJiggleByBone.set(r.boneIndex, deepClone(meta.jiggleRules[i]));
  }

  state.mirrorVrdMap = buildMirrorMap(meta.vrdRules, meta.bones);
  state.mirrorJigMap = buildMirrorMap(meta.jiggleRules, meta.bones);

  // 缓存 invBind 矩阵 & 预分配求解缓冲
  const nBones = meta.boneCount;
  state.invBindMats = meta.bones.map(b => new Float64Array(b.invBindMatrixCol));
  bufLocalP = Array.from({ length: nBones }, () => [0, 0, 0]);
  bufLocalQ = Array.from({ length: nBones }, () => [1, 0, 0, 0]);
  bufModelWorld = Array.from({ length: nBones }, () => mat4Identity());
  bufModelGoal = Array.from({ length: nBones }, () => mat4Identity());
  bufSkinFloat32 = new Float32Array(nBones * 16);

  // 记录 Pelvis 静止世界旋转（用于 Manuka 配方前抬/外展方向）
  const pelIdx = meta.keyBones.pelvis >= 0 ? meta.keyBones.pelvis : 0;
  state.pelvisStandR3 = quatToMat3(meta.bones[pelIdx].restLocalQuat);

  // 更新同 VPK 内可选 MDL 切换栏
  const vpkSel = $('vpkMdlSelect');
  const mdls = meta.availableMdls || [];
  if (mdls.length > 1) {
    vpkSel.innerHTML = '';
    for (const m of mdls) {
      const opt = document.createElement('option');
      opt.value = m;
      opt.textContent = m.split('/').pop();
      if (m.toLowerCase() === (meta.mdlRel || '').toLowerCase()) opt.selected = true;
      vpkSel.appendChild(opt);
    }
    vpkSel.classList.remove('hidden');
  } else {
    vpkSel.classList.add('hidden');
  }

  // 下载紧凑二进制几何体并挂载到 Three.js 视口
  setLoading(true, '正在加载 3D 网格与 VTF 贴图...');
  const geomResp = await fetch(`/api/model/${encodeURIComponent(meta.modelId)}/geometry`);
  const geomBuf = await geomResp.arrayBuffer();
  viewport.loadModel(meta, geomBuf);

  // 重置物理、快照与调参 UI
  resetPhysicsState();
  state.snapshotA = null;
  state.snapshotB = null;
  $('btnLoadA').disabled = true;
  $('btnLoadB').disabled = true;
  state.lastExportVrdText = '';
  state.lastExportJigText = '';
  $('txtExportVrd').value = '';
  $('txtExportJig').value = '';
  $('vrdExportAudit').innerHTML = '';
  $('btnCopyVrd').disabled = $('btnDlVrd').disabled = $('btnSaveVrd').disabled = true;
  $('btnCopyJig').disabled = $('btnDlJig').disabled = $('btnSaveJig').disabled = true;

  refreshVrdSelectors();
  refreshJiggleSelectors();

  // 加载当前选定动画
  await loadAnimation(state.currentAnimId, state.currentAnimFixedFrame);
  showToast(`已加载：${meta.title}（${meta.boneCount}骨 · ${meta.vrdCount} VRD · ${meta.jiggleCount} 飘骨）`);
}

async function loadAnimation(animId, fixedFrame = null) {
  if (!state.meta) return;
  state.currentAnimId = animId;
  state.currentAnimFixedFrame = fixedFrame;
  const qs = new URLSearchParams({
    name: animId,
    ik: state.useIK ? '1' : '0',
  });
  if (fixedFrame !== null && fixedFrame !== undefined && fixedFrame !== '') {
    qs.set('frame', String(fixedFrame));
  }
  const resp = await fetch(`/api/model/${encodeURIComponent(state.meta.modelId)}/anim?${qs}`);
  if (!resp.ok) {
    const err = await resp.json().catch(() => ({}));
    throw new Error(err.error || `加载动画失败 (${resp.status})`);
  }
  const buf = await resp.arrayBuffer();
  const dv = new DataView(buf);
  const frameCount = dv.getUint32(4, true);
  const boneCount = dv.getUint32(8, true);
  const fps = dv.getFloat32(12, true);
  const defaultSpeed = dv.getFloat32(16, true);
  const frames = new Float32Array(buf, 20);

  state.anim = { name: animId, frameCount, boneCount, fps, defaultSpeed, frames };
  state.animTimeSec = 0.0;

  // 若切到单帧姿态则自动暂停以便观察；多帧则保持播放
  if (frameCount <= 1) {
    state.playing = false;
  } else {
    state.playing = true;
  }
  updatePlayButton();

  // 更新时间轴与默认模拟移速
  const sl = $('timelineSlider');
  sl.max = String(Math.max(1, frameCount - 1));
  sl.value = '0';
  $('frameLabel').textContent = `0 / ${frameCount}`;

  state.targetMoveSpeed = defaultSpeed;
  state.curMoveSpeed = defaultSpeed;
  $('rngMoveSpeed').value = String(Math.round(defaultSpeed));
  $('valMoveSpeed').textContent = `${Math.round(defaultSpeed)} in/s`;

  jiggleSolver.reset();
  drawVrdCurve();
}

function resetPhysicsState() {
  state.entityPos = [0, 0, 0];
  state.entityYaw = 0.0;
  state.turnRemaining = 0.0;
  state.shakeTime = 0.0;
  state.curMoveSpeed = state.targetMoveSpeed;
  jiggleSolver.reset();
}

// =========================================================================
// 核心每帧 1:1 Source 仿真与渲染主循环
// =========================================================================
let lastRafTs = 0;
let physAccumulator = 0;
let fpsFrameCnt = 0;
let fpsLastTs = 0;
let displayFps = 60;
let hudLastTs = 0;

function mainLoop(ts) {
  requestAnimationFrame(mainLoop);
  if (!lastRafTs) { lastRafTs = ts; fpsLastTs = ts; }
  const rawDt = clamp((ts - lastRafTs) / 1000.0, 0.001, 0.05);
  lastRafTs = ts;

  fpsFrameCnt++;
  if (ts - fpsLastTs >= 500) {
    displayFps = Math.round((fpsFrameCnt * 1000) / (ts - fpsLastTs));
    fpsFrameCnt = 0;
    fpsLastTs = ts;
  }

  if (!state.meta || !state.anim) {
    viewport.render();
    return;
  }

  const fixedDt = 1.0 / state.simFps;
  physAccumulator += rawDt;
  // 限制最多追赶 4 步，避免切标签回来卡死
  let steps = 0;
  while (physAccumulator >= fixedDt && steps < 4) {
    stepSimulation(fixedDt);
    physAccumulator -= fixedDt;
    steps++;
  }
  if (steps === 0) {
    // 即使暂停或超高刷，也每帧用当前参数重算 VRD 以保证拖滑块零延迟
    evaluateAndUploadFrame(0, false);
  }

  viewport.render();

  if (ts - hudLastTs >= 90) {
    hudLastTs = ts;
    updateHudAndLiveWidgets();
  }
}

function stepSimulation(dt) {
  // 1. 推进动画时间
  if (state.playing && state.anim.frameCount > 1) {
    const dur = state.anim.frameCount / Math.max(1, state.anim.fps);
    state.animTimeSec = (state.animTimeSec + dt * state.playSpeed) % dur;
    if (state.animTimeSec < 0) state.animTimeSec += dur;
  }

  // 2. 推进虚拟实体位移、急停平滑、180°急转与摇晃冲量
  // 急停时 curMoveSpeed 瞬间归零，其余情况按响应速度跟进 targetMoveSpeed
  state.curMoveSpeed += (state.targetMoveSpeed - state.curMoveSpeed) * Math.min(1.0, dt * 10.0);

  if (Math.abs(state.turnRemaining) > 1e-4) {
    const stepYaw = Math.sign(state.turnRemaining) * Math.min(Math.abs(state.turnRemaining), dt * 13.5);
    state.entityYaw += stepYaw;
    state.turnRemaining -= stepYaw;
  }

  // 角色正面在 Source 为 -Y，经 entityYaw(绕Z) 旋转后的前进单位方向 = (sin(yaw), -cos(yaw), 0)
  const fwdX = Math.sin(state.entityYaw);
  const fwdY = -Math.cos(state.entityYaw);
  state.entityPos[0] += fwdX * state.curMoveSpeed * dt;
  state.entityPos[1] += fwdY * state.curMoveSpeed * dt;

  // 摇晃脉冲（给横向 X 轴一个衰减正弦抖动，专测回弹阻尼！）
  let shakeOffsetX = 0;
  if (state.shakeTime > 0) {
    state.shakeTime = Math.max(0, state.shakeTime - dt);
    const decay = state.shakeTime / 0.85;
    shakeOffsetX = Math.sin((0.85 - state.shakeTime) * 26.0) * 6.5 * decay;
  }

  evaluateAndUploadFrame(dt, true, shakeOffsetX);
}

function evaluateAndUploadFrame(dt, stepJiggle, shakeOffsetX = 0) {
  const meta = state.meta;
  const anim = state.anim;
  const nBones = meta.boneCount;
  const frames = anim.frames;

  // 1. 采样动画帧（位置 LERP + 四元数 SLERP）
  const fFloat = anim.frameCount > 1 ? (state.animTimeSec * anim.fps) % anim.frameCount : 0;
  const f0 = Math.floor(fFloat) % anim.frameCount;
  const f1 = (f0 + 1) % anim.frameCount;
  const alpha = anim.frameCount > 1 ? (fFloat - Math.floor(fFloat)) : 0;

  const stride = nBones * 7;
  const off0 = f0 * stride;
  const off1 = f1 * stride;

  for (let bi = 0; bi < nBones; bi++) {
    const o0 = off0 + bi * 7;
    const o1 = off1 + bi * 7;
    const lp = bufLocalP[bi];
    lp[0] = frames[o0 + 0] + (frames[o1 + 0] - frames[o0 + 0]) * alpha;
    lp[1] = frames[o0 + 1] + (frames[o1 + 1] - frames[o0 + 1]) * alpha;
    lp[2] = frames[o0 + 2] + (frames[o1 + 2] - frames[o0 + 2]) * alpha;

    const q0 = [frames[o0 + 3], frames[o0 + 4], frames[o0 + 5], frames[o0 + 6]];
    if (alpha > 1e-4) {
      const q1 = [frames[o1 + 3], frames[o1 + 4], frames[o1 + 5], frames[o1 + 6]];
      bufLocalQ[bi] = quatSlerp(q0, q1, alpha);
    } else {
      bufLocalQ[bi] = q0;
    }
  }

  // 实体世界变换（含横向摇晃冲量）
  const entPos = [state.entityPos[0] + shakeOffsetX, state.entityPos[1], state.entityPos[2]];
  mat4FromZRotPos(state.entityYaw, entPos, tmpEntityMat);
  mat4InvertRigid(tmpEntityMat, tmpEntityInv);

  // 可选测试微风加速度（从正面吹向背面 +Y，附加轻微脉动）
  let windAccel = null;
  if (state.windStrength > 0.5) {
    const gust = 0.8 + 0.35 * Math.sin(jiggleSolver.currentTime * 4.2) + 0.2 * Math.cos(jiggleSolver.currentTime * 7.7);
    const wMag = state.windStrength * gust;
    windAccel = [
      Math.sin(jiggleSolver.currentTime * 2.1) * wMag * 0.25,
      wMag,
      wMag * 0.15,
    ];
  }

  if (stepJiggle && dt > 0) {
    jiggleSolver.beginStep(dt);
  }

  // 确定当前需要高亮和绘制限角锥的骨骼集合
  const highlightSet = getCurrentHighlightBoneSet();
  const coneItems = [];

  // 2. 严格按骨序 0..N-1 级联评估 VRD -> ModelWorld -> Jigglebone -> SkinMatrix
  for (let bi = 0; bi < nBones; bi++) {
    const vrdRule = state.vrdByBone.get(bi);
    if (vrdRule) {
      const qc = bufLocalQ[vrdRule.ctrlIndex];
      const res = evalVrdRule(vrdRule, qc, state.strictNoAlign);
      bufLocalP[bi][0] = res.pos[0];
      bufLocalP[bi][1] = res.pos[1];
      bufLocalP[bi][2] = res.pos[2];
      bufLocalQ[bi] = res.quat;
      state.lastVrdEval.set(bi, res);
    }

    mat4FromPosQuat(bufLocalP[bi], bufLocalQ[bi], tmpMatLocal);
    const par = meta.bones[bi].parent;
    if (par >= 0) {
      mat4Mul(bufModelWorld[par], tmpMatLocal, bufModelWorld[bi]);
    } else {
      bufModelWorld[bi].set(tmpMatLocal);
    }

    const jigRule = state.jiggleByBone.get(bi);
    if (jigRule) {
      // 保存未施加物理前的目标姿态（模型空间）供限角锥绘制
      bufModelGoal[bi].set(bufModelWorld[bi]);
      mat4Mul(tmpEntityMat, bufModelWorld[bi], tmpMatGoalW);
      if (stepJiggle && dt > 0) {
        jiggleSolver.solveBone(bi, jigRule.params, tmpMatGoalW, tmpMatOutW, windAccel);
        mat4Mul(tmpEntityInv, tmpMatOutW, bufModelWorld[bi]);
      } else {
        // 暂停或子帧期间保持现有物理 tipPos 结果不重置
        const st = jiggleSolver.states.get(bi);
        if (st) {
          jiggleSolver.solveBone(bi, jigRule.params, tmpMatGoalW, tmpMatOutW, windAccel);
          mat4Mul(tmpEntityInv, tmpMatOutW, bufModelWorld[bi]);
        }
      }

      if (highlightSet.has(bi)) {
        const flags = jigRule.params.flags | 0;
        const angLim = (flags & JIGGLE_HAS_ANGLE_CONSTRAINT) ? (jigRule.params.angleLimitDeg ?? 16) : 0;
        coneItems.push({
          boneIndex: bi,
          goalMX: bufModelGoal[bi],
          curMX: bufModelWorld[bi],
          length: jigRule.params.length,
          angleLimitDeg: angLim,
        });
      }
    }

    mat4Mul(bufModelWorld[bi], state.invBindMats[bi], tmpMatSkin);
    const off = bi * 16;
    for (let k = 0; k < 16; k++) bufSkinFloat32[off + k] = tmpMatSkin[k];
  }

  // 记录左/右大腿相对静止的抬起角供 HUD 显示
  const iLT = meta.keyBones.lThigh;
  const iRT = meta.keyBones.rThigh;
  state.lastLocalQ = bufLocalQ;
  if (iLT >= 0) state.lastThighAngles[0] = quatAngleDeg(meta.bones[iLT].restLocalQuat, bufLocalQ[iLT]);
  if (iRT >= 0) state.lastThighAngles[1] = quatAngleDeg(meta.bones[iRT].restLocalQuat, bufLocalQ[iRT]);

  viewport.setGroundScroll(entPos[0], entPos[1], state.entityYaw);
  viewport.updateFrame(bufSkinFloat32, bufModelWorld, highlightSet, coneItems);
}

function getCurrentHighlightBoneSet() {
  const set = new Set();
  if (state.activeTab === 'vrd') {
    for (const r of getVrdTargetRules()) set.add(r.boneIndex);
    if (state.selectedVrdBone >= 0) set.add(state.selectedVrdBone);
  } else if (state.activeTab === 'jiggle') {
    for (const r of getJiggleTargetRules()) set.add(r.boneIndex);
    if (state.selectedJiggleBone >= 0) set.add(state.selectedJiggleBone);
  }
  return set;
}

// =========================================================================
// HUD、时间轴与实时曲线图更新
// =========================================================================
function updateHudAndLiveWidgets() {
  if (!state.meta || !state.anim) return;

  // 时间轴
  if (state.playing && state.anim.frameCount > 1) {
    const f = Math.floor((state.animTimeSec * state.anim.fps) % state.anim.frameCount);
    $('timelineSlider').value = String(f);
    $('frameLabel').textContent = `${f} / ${state.anim.frameCount}`;
  }

  // 大腿抬角
  $('hudThighs').textContent = `${state.lastThighAngles[0].toFixed(1)}° / ${state.lastThighAngles[1].toFixed(1)}°`;

  // 当前选中 VRD 骨掀起角
  const selVrd = state.selectedVrdBone >= 0 ? state.lastVrdEval.get(state.selectedVrdBone) : null;
  $('hudVrdLift').textContent = selVrd ? `${selVrd.liftDeg.toFixed(1)}°` : '—';

  // 全局 VRD 健康灯（同时监控反半球翻号 + 3D 脱靶归零跳变！）
  let badCnt = 0;
  let zeroHitCnt = 0;
  let maxNegW = 0;
  for (const r of state.vrdByBone.values()) {
    if (r.category !== 'skirt') continue;
    const aud = auditVrdRule(r);
    if (aud.status === 'danger') badCnt++;
    const ev = state.lastVrdEval.get(r.boneIndex);
    if (ev) {
      if (ev.negW > maxNegW) maxNegW = ev.negW;
      if (ev.zeroHit) zeroHitCnt++;
    }
  }
  const badge = $('hudVrdHealth');
  if (badCnt > 0 || maxNegW > 1e-4) {
    badge.className = 'hud-badge danger';
    badge.textContent = `⚠ 翻号风险 (${badCnt}骨)`;
  } else if (zeroHitCnt > 0) {
    badge.className = 'hud-badge warn';
    badge.textContent = `⚠ VRD脱靶归零 (${zeroHitCnt}骨)`;
  } else {
    badge.className = 'hud-badge ok';
    badge.textContent = '✓ 同半球·全命中';
  }

  // Jiggle 最大偏转角与发散告警
  const jTxt = jiggleSolver.blowupCount > 0
    ? `${jiggleSolver.maxDeflectionDeg.toFixed(1)}° (⚠已防爆${jiggleSolver.blowupCount})`
    : `${jiggleSolver.maxDeflectionDeg.toFixed(1)}°`;
  $('hudJiggleDefl').textContent = jTxt;
  $('hudSpeedFps').textContent = `${Math.round(state.curMoveSpeed)} in/s · ${displayFps} FPS`;

  // 如果当前处于 Trigger 精调页，实时更新激活权重进度条
  if (state.activeTab === 'vrd' && $('vrd-sub-triggers').classList.contains('active') && selVrd) {
    const bars = document.querySelectorAll('#triggerList .trig-item');
    bars.forEach((el, idx) => {
      const w = selVrd.activeWeights[idx] || 0;
      el.classList.toggle('active-hit', w > 0.01);
      const fill = el.querySelector('.trig-wbar > div');
      const wTxt = el.querySelector('.trig-wtxt');
      if (fill) fill.style.width = `${Math.min(100, w * 100).toFixed(1)}%`;
      if (wTxt) wTxt.textContent = `w=${w.toFixed(2)}`;
    });
  }

  // 在曲线图上动态刷新当前大腿角度标记点
  if (state.activeTab === 'vrd') {
    drawVrdCurve();
  }
}

/** 实时绘制：大腿前抬 0°→130° vs 选中裙摆 VRD 骨掀起角曲线 */
function drawVrdCurve() {
  const canvas = $('vrdCurveCanvas');
  if (!canvas || !state.meta) return;
  const ctx = canvas.getContext('2d');
  const W = canvas.width;
  const H = canvas.height;
  ctx.clearRect(0, 0, W, H);

  const rule = state.vrdByBone.get(state.selectedVrdBone);
  if (!rule) {
    ctx.fillStyle = '#64748b';
    ctx.font = '12px sans-serif';
    ctx.fillText('当前模型无裙摆 VRD 骨', 16, H / 2);
    return;
  }

  $('curveBoneHint').textContent = `${rule.boneName} (${rule.triggers.length}T)`;

  const padL = 32, padR = 12, padT = 12, padB = 22;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const maxX = 135.0;
  const maxY = 95.0;

  const toX = (deg) => padL + (deg / maxX) * plotW;
  const toY = (deg) => padT + plotH - (clamp(deg, 0, maxY) / maxY) * plotH;

  // 网格线
  ctx.strokeStyle = 'rgba(71, 85, 105, 0.35)';
  ctx.lineWidth = 1;
  ctx.font = '10px Consolas, monospace';
  ctx.fillStyle = '#64748b';
  for (const yv of [0, 30, 60, 90]) {
    const py = toY(yv);
    ctx.beginPath(); ctx.moveTo(padL, py); ctx.lineTo(W - padR, py); ctx.stroke();
    ctx.fillText(`${yv}°`, 4, py + 3);
  }
  for (const xv of [0, 30, 60, 90, 120]) {
    const px = toX(xv);
    ctx.beginPath(); ctx.moveTo(px, padT); ctx.lineTo(px, padT + plotH); ctx.stroke();
    ctx.fillText(`${xv}°`, px - 8, H - 6);
  }

  // 关键参考姿态竖线：跑步 46°、步枪蹲 90°、手枪蹲 130°
  const refs = [
    { x: 46, label: '跑', color: 'rgba(56,189,248,0.55)' },
    { x: 90, label: '蹲', color: 'rgba(74,222,128,0.6)' },
    { x: 130, label: '手枪蹲', color: 'rgba(251,146,60,0.65)' },
  ];
  ctx.save();
  ctx.setLineDash([3, 3]);
  for (const rf of refs) {
    const px = toX(rf.x);
    ctx.strokeStyle = rf.color;
    ctx.beginPath(); ctx.moveTo(px, padT); ctx.lineTo(px, padT + plotH); ctx.stroke();
    ctx.fillStyle = rf.color;
    ctx.fillText(rf.label, px - (rf.label.length > 1 ? 18 : 5), padT + 9);
  }
  ctx.restore();

  // 计算 Pelvis 局部空间前抬轴
  const R = state.pelvisStandR3;
  const fwdAxisPel = vec3Norm([-R[0], -R[1], -R[2]]);
  const qCtrl0 = rule.ctrlRestQuat;

  // 先画灰色虚线：原厂 VRD 基准曲线（便于实时对比改了多少！）
  const origRule = state.origVrdByBone.get(rule.boneIndex);
  if (origRule) {
    ctx.save();
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    for (let deg = 0; deg <= 135; deg += 2) {
      const qc = quatNorm(quatMul(axisAngleToQuat(fwdAxisPel, deg), qCtrl0));
      const ev0 = evalVrdRule(origRule, qc, state.strictNoAlign);
      const px = toX(deg);
      const py = toY(ev0.liftDeg);
      if (deg === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.55)';
    ctx.lineWidth = 1.5;
    ctx.stroke();
    ctx.restore();
  }

  // 再画亮蓝实线：当前生效曲线
  ctx.beginPath();
  let hasNegW = false;
  for (let deg = 0; deg <= 135; deg += 2) {
    const qc = quatNorm(quatMul(axisAngleToQuat(fwdAxisPel, deg), qCtrl0));
    const ev = evalVrdRule(rule, qc, state.strictNoAlign);
    if (ev.negW > 1e-4) hasNegW = true;
    const px = toX(deg);
    const py = toY(ev.liftDeg);
    if (deg === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  }
  ctx.strokeStyle = hasNegW ? '#ef4444' : '#38bdf8';
  ctx.lineWidth = 2.2;
  ctx.stroke();

  // 绘制当前动画帧实时落点
  const evCur = state.lastVrdEval.get(rule.boneIndex);
  const isR = (rule.ctrlName || '').toLowerCase().includes('_r_');
  const curThighDeg = isR ? state.lastThighAngles[1] : state.lastThighAngles[0];
  if (evCur) {
    const cx = toX(clamp(curThighDeg, 0, maxX));
    const cy = toY(evCur.liftDeg);
    ctx.fillStyle = '#f43f5e';
    ctx.beginPath();
    ctx.arc(cx, cy, 4, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = '#fff';
    ctx.lineWidth = 1.2;
    ctx.stroke();
  }
}

// =========================================================================
// VRD 调参面板逻辑
// =========================================================================
function getSkirtVrdRules() {
  return Array.from(state.vrdByBone.values()).filter(r => r.category === 'skirt');
}

function getVrdTargetRules() {
  const skirts = getSkirtVrdRules();
  if (state.vrdScope === 'all_skirt') return skirts;
  if (state.vrdScope === 'front' || state.vrdScope === 'side' || state.vrdScope === 'back') {
    const hits = skirts.filter(r => r.zone === state.vrdScope);
    return hits.length > 0 ? hits : skirts;
  }
  // single 模式
  const out = [];
  const r = state.vrdByBone.get(state.selectedVrdBone);
  if (r) {
    out.push(r);
    if (state.vrdMirror) {
      const mIdx = state.mirrorVrdMap.get(r.boneIndex);
      if (mIdx !== undefined && state.vrdByBone.has(mIdx)) out.push(state.vrdByBone.get(mIdx));
    }
  }
  return out;
}

function refreshVrdSelectors() {
  const sel = $('vrdBoneSelect');
  sel.innerHTML = '';
  const allVrd = Array.from(state.vrdByBone.values());
  const skirts = allVrd.filter(r => r.category === 'skirt');
  const others = allVrd.filter(r => r.category !== 'skirt');

  if (skirts.length > 0) {
    const og = document.createElement('optgroup');
    og.label = `裙摆 VRD (${skirts.length})`;
    for (const r of skirts) {
      const opt = document.createElement('option');
      opt.value = String(r.boneIndex);
      const zoneZh = r.zone === 'front' ? '前' : (r.zone === 'side' ? '侧' : '后');
      opt.textContent = `${r.boneName} [${zoneZh}/${r.side} · ${r.triggers.length}T]`;
      og.appendChild(opt);
    }
    sel.appendChild(og);
  }
  if (others.length > 0) {
    const og = document.createElement('optgroup');
    og.label = `脚部/前臂等只读参考 (${others.length})`;
    for (const r of others) {
      const opt = document.createElement('option');
      opt.value = String(r.boneIndex);
      opt.textContent = `${r.boneName} [${r.category} · ${r.triggers.length}T]`;
      og.appendChild(opt);
    }
    sel.appendChild(og);
  }

  state.selectedVrdBone = skirts.length > 0 ? skirts[0].boneIndex : (allVrd.length > 0 ? allVrd[0].boneIndex : -1);
  if (state.selectedVrdBone >= 0) sel.value = String(state.selectedVrdBone);

  renderVrdAuditStrip();
  renderTriggerEditor();
  syncVrdSlidersFromCurrentRule();
  drawVrdCurve();
}

function updateVrdBoneSelectLabels() {
  const sel = $('vrdBoneSelect');
  if (!sel) return;
  for (const opt of sel.options) {
    const bi = parseInt(opt.value, 10);
    const r = state.vrdByBone.get(bi);
    if (!r) continue;
    if (r.category === 'skirt') {
      const zoneZh = r.zone === 'front' ? '前' : (r.zone === 'side' ? '侧' : '后');
      opt.textContent = `${r.boneName} [${zoneZh}/${r.side} · ${r.triggers.length}T]`;
    } else {
      opt.textContent = `${r.boneName} [${r.category} · ${r.triggers.length}T]`;
    }
  }
}

/**
 * 从当前选中裙骨的实际 VRD 规则反推测量特征值，同步回显到 Manuka 与倍率滑块（不改写 triggers）。
 */
function syncVrdSlidersFromCurrentRule(resetScaleSliders = true) {
  if (resetScaleSliders) {
    $('scLift').value = $('scTol').value = $('scPos').value = '1.0';
    $('scBias').value = $('scRunBias').value = $('scCrouchBias').value = $('scHighBias').value = '0';
    $('valScLift').textContent = $('valScTol').textContent = $('valScPos').textContent = '1.00x';
    $('valScBias').textContent = $('valScRunBias').textContent = $('valScCrouchBias').textContent = $('valScHighBias').textContent = '0°';
  }
  const rule = state.vrdByBone.get(state.selectedVrdBone);
  if (!rule) return;

  const R = state.pelvisStandR3;
  // R 为行主序，R^T * v 为按行线性组合：
  //   R^T * [-1, 0, 0] = [-R[0], -R[1], -R[2]]
  //   R^T * [ 0, s, 0] = [ R[3]*s, R[4]*s, R[5]*s]
  const fwdAxisPel = vec3Norm([-R[0], -R[1], -R[2]]);
  const isRight = (rule.ctrlName || '').toLowerCase().includes('_r_') || rule.side === 'R';
  const abdSign = isRight ? 1.0 : -1.0;
  const abdAxisPel = vec3Norm([R[3] * abdSign, R[4] * abdSign, R[5] * abdSign]);
  const pushDirPel = vec3Norm([-R[3], -R[4], -R[5]]);
  const qCtrl0 = rule.ctrlRestQuat;

  const makePose = (fwdDeg, abdDeg) => {
    let q = qCtrl0.slice();
    if (Math.abs(abdDeg) > 1e-4) q = quatMul(axisAngleToQuat(abdAxisPel, abdDeg), q);
    if (Math.abs(fwdDeg) > 1e-4) q = quatMul(axisAngleToQuat(fwdAxisPel, fwdDeg), q);
    return quatNorm(q);
  };
  const probe = (fwdDeg, abdDeg) => evalVrdRule(rule, makePose(fwdDeg, abdDeg), state.strictNoAlign);
  const hasTriggerNear = (fwdDeg, abdDeg, maxDistDeg = 20.0) => {
    const targetQ = makePose(fwdDeg, abdDeg);
    return rule.triggers.some(t => quatAngleDeg(t.qt, targetQ) <= maxDistDeg);
  };

  // 非全局兜底锚点 (<170°) 的中位容差
  const finiteTols = rule.triggers.map(t => t.tolDeg).filter(v => v < 170).sort((a, b) => a - b);
  const medTol = finiteTols.length > 0 ? finiteTols[Math.floor(finiteTols.length / 2)] : 90;

  const ev45 = probe(45, 0);
  const ev90 = probe(90, 0);
  const evAbd = probe(90, 30);
  const ev125 = probe(125, 0);
  const evBack = probe(-30, 0);

  // 估算站立死区（0°→24° 内掀角保持 <1° 的最大角；若无真实死区锚点且 <3° 则记 0°）
  let dz = 0;
  for (let d = 2; d <= 24; d += 2) {
    if (probe(d, 0).liftDeg < 1.0) dz = d;
    else break;
  }
  if (dz < 3) dz = 0;

  // 估算 90° 下蹲时相对静姿的前向微撑位移
  const dp = [
    ev90.pos[0] - rule.restLocalPos[0],
    ev90.pos[1] - rule.restLocalPos[1],
    ev90.pos[2] - rule.restLocalPos[2],
  ];
  const outPush = clamp(dp[0] * pushDirPel[0] + dp[1] * pushDirPel[1] + dp[2] * pushDirPel[2], 0, 3.5);

  $('mkTol').value = String(Math.round(clamp(medTol, 48, 115)));
  $('mkLift45').value = String(Math.round(clamp(ev45.liftDeg, 0, 65)));
  $('mkLift90').value = String(Math.round(clamp(ev90.liftDeg, 0, 90)));
  $('mkLiftAbd').value = String(Math.round(clamp(evAbd.liftDeg, 0, 90)));
  $('mkLift125').value = String(Math.round(clamp(ev125.liftDeg, 0, 105)));
  $('mkBackLift').value = String(Math.round(clamp(evBack.liftDeg, -15, 45)));
  $('mkDeadzone').value = String(Math.round(clamp(dz, 0, 24)));
  $('mkAxisTilt').value = '0';
  $('mkOutPush').value = outPush.toFixed(1);
  // 精准探测原 VRD 是否真正包含对应锚点，避免 Manuka 原厂被错误勾上多余锚点
  $('mkEnNeutral').checked = hasTriggerNear(0, 30, 20.0);
  $('mkEn125').checked = hasTriggerNear(125, 10, 22.0) || (ev125.liftDeg > ev90.liftDeg + 4.0);
  $('mkEnBack').checked = hasTriggerNear(-30, 0, 20.0);
  updateManukaLabels();
}

function renderVrdAuditStrip() {
  const el = $('vrdAuditStrip');
  const rule = state.vrdByBone.get(state.selectedVrdBone);
  if (!rule) {
    el.innerHTML = '<span>未选中 VRD 骨</span>';
    return;
  }
  const aud = auditVrdRule(rule);
  const tagCls = aud.status === 'ok' ? 'ok' : (aud.status === 'warn' ? 'warn' : 'danger');
  const tagTxt = aud.status === 'ok' ? '✓ 同半球安全' : (aud.status === 'warn' ? '⚠ 夹角偏大' : '✕ 翻号高危');
  el.innerHTML = `
    <span>驱动: <b>${rule.ctrlName.replace('ValveBiped.', '')}</b> · ${aud.triggerCount}/32T · minDot=${aud.minPairDot.toFixed(3)}</span>
    <span class="hud-badge ${tagCls}">${tagTxt}</span>
  `;
}

function readManukaForm() {
  return {
    toleranceDeg: parseFloat($('mkTol').value),
    lift45Deg: parseFloat($('mkLift45').value),
    lift90Deg: parseFloat($('mkLift90').value),
    liftCrouchAbdDeg: parseFloat($('mkLiftAbd').value),
    lift125Deg: parseFloat($('mkLift125').value),
    backLiftDeg: parseFloat($('mkBackLift').value),
    deadzoneDeg: parseFloat($('mkDeadzone').value),
    axisTiltDeg: parseFloat($('mkAxisTilt').value),
    outPushInch: parseFloat($('mkOutPush').value),
    enableNeutralAnchor: $('mkEnNeutral').checked,
    enableHighCrouch125: $('mkEn125').checked,
    enableBackAnchor: $('mkEnBack').checked,
  };
}

function updateManukaLabels() {
  $('valMkTol').textContent = `${$('mkTol').value}°`;
  $('valMkLift45').textContent = `${$('mkLift45').value}°`;
  $('valMkLift90').textContent = `${$('mkLift90').value}°`;
  $('valMkLiftAbd').textContent = `${$('mkLiftAbd').value}°`;
  $('valMkLift125').textContent = `${$('mkLift125').value}°`;
  $('valMkBackLift').textContent = `${$('mkBackLift').value}°`;
  $('valMkDeadzone').textContent = `${$('mkDeadzone').value}°`;
  $('valMkAxisTilt').textContent = `${$('mkAxisTilt').value}°`;
  $('valMkOutPush').textContent = `${parseFloat($('mkOutPush').value).toFixed(1)}"`;
}

function probeOrigLiftAt(origRule, fwdDeg) {
  if (!origRule) return 0.0;
  const R = state.pelvisStandR3;
  const fwdAxisPel = vec3Norm([-R[0], -R[1], -R[2]]);
  const q = quatNorm(quatMul(axisAngleToQuat(fwdAxisPel, fwdDeg), origRule.ctrlRestQuat));
  return evalVrdRule(origRule, q, state.strictNoAlign).liftDeg;
}

function applyManukaGeneratorToScope(isPresetClick = false) {
  updateManukaLabels();
  const cfg = readManukaForm();
  const targets = getVrdTargetRules();

  // 以当前预览骨的原厂 90° 掀角为 1.0 基准：
  //   - 预览骨本身永远严格等于滑块设定值（绝不会被错误乘以 0.72 / 0.35 打折！）
  //   - 全部裙摆模式下拖动滑块时，其他裙骨按各自原厂掀角比例等比跟随，避免整圈乱跳；
  //   - 仅当点击一键预设（如 Manuka 90°宽容差）且选全部裙摆时，按区域默认衰减。
  const selOrig = state.origVrdByBone.get(state.selectedVrdBone);
  const selOrig90 = Math.max(5.0, probeOrigLiftAt(selOrig, 90));

  for (const r of targets) {
    const localCfg = { ...cfg };
    if (state.vrdScope === 'all_skirt' && r.boneIndex !== state.selectedVrdBone) {
      if (isPresetClick) {
        const refZone = selOrig ? selOrig.zone : 'front';
        const zoneWeight = (z) => (z === 'front' ? 1.0 : (z === 'side' ? 0.72 : 0.35));
        const ratio = clamp(zoneWeight(r.zone) / zoneWeight(refZone), 0.25, 1.35);
        localCfg.lift45Deg = cfg.lift45Deg * ratio;
        localCfg.lift90Deg = cfg.lift90Deg * ratio;
        localCfg.liftCrouchAbdDeg = cfg.liftCrouchAbdDeg * ratio;
        localCfg.lift125Deg = cfg.lift125Deg * ratio;
        localCfg.outPushInch = cfg.outPushInch * (r.zone === 'back' ? 0 : Math.min(1.0, ratio));
      } else {
        const rOrig = state.origVrdByBone.get(r.boneIndex);
        const rOrig90 = probeOrigLiftAt(rOrig, 90);
        const ratio = rOrig90 > 1.0 ? clamp(rOrig90 / selOrig90, 0.15, 1.45) : 0.0;
        localCfg.lift45Deg = cfg.lift45Deg * ratio;
        localCfg.lift90Deg = cfg.lift90Deg * ratio;
        localCfg.liftCrouchAbdDeg = cfg.liftCrouchAbdDeg * ratio;
        localCfg.lift125Deg = cfg.lift125Deg * ratio;
        localCfg.outPushInch = cfg.outPushInch * Math.min(1.0, ratio);
      }
    }
    r.triggers = generateManukaVrdTriggers(r, state.pelvisStandR3, localCfg);
  }
  renderVrdAuditStrip();
  renderTriggerEditor();
  updateVrdBoneSelectLabels();
  drawVrdCurve();
}

function applyScaleToScope() {
  const liftScale = parseFloat($('scLift').value);
  const liftBiasDeg = parseFloat($('scBias').value);
  const runBiasDeg = parseFloat($('scRunBias').value);
  const crouchBiasDeg = parseFloat($('scCrouchBias').value);
  const highCrouchBiasDeg = parseFloat($('scHighBias').value);
  const tolScale = parseFloat($('scTol').value);
  const posScale = parseFloat($('scPos').value);
  const fmtDeg = (v) => `${v > 0 ? '+' : ''}${Math.round(v)}°`;
  $('valScLift').textContent = `${liftScale.toFixed(2)}x`;
  $('valScBias').textContent = fmtDeg(liftBiasDeg);
  $('valScRunBias').textContent = fmtDeg(runBiasDeg);
  $('valScCrouchBias').textContent = fmtDeg(crouchBiasDeg);
  $('valScHighBias').textContent = fmtDeg(highCrouchBiasDeg);
  $('valScTol').textContent = `${tolScale.toFixed(2)}x`;
  $('valScPos').textContent = `${posScale.toFixed(2)}x`;

  const targets = getVrdTargetRules();
  for (const r of targets) {
    const orig = state.origVrdByBone.get(r.boneIndex);
    if (!orig) continue;
    r.triggers = buildScaledVrdTriggers(orig, {
      liftScale, liftBiasDeg, runBiasDeg, crouchBiasDeg, highCrouchBiasDeg, tolScale, posScale,
    });
  }
  renderVrdAuditStrip();
  renderTriggerEditor();
  updateVrdBoneSelectLabels();
  drawVrdCurve();
}

function renderTriggerEditor() {
  const box = $('triggerList');
  box.innerHTML = '';
  const rule = state.vrdByBone.get(state.selectedVrdBone);
  if (!rule) return;

  const qRest = rule.restLocalQuat;
  rule.triggers.forEach((t, idx) => {
    const liftDeg = quatAngleDeg(qRest, t.qo);
    const div = document.createElement('div');
    div.className = 'trig-item';
    div.innerHTML = `
      <div class="trig-top">
        <span><b>#T${idx}</b> · 掀角 <b>${liftDeg.toFixed(1)}°</b></span>
        <span class="trig-wtxt" style="font-family:Consolas;color:#94a3b8;">w=0.00</span>
        <button class="btn-mini danger" data-del="${idx}" title="删除该 Trigger">删除</button>
      </div>
      <div class="trig-wbar"><div style="width:0%"></div></div>
      <div class="trig-grid">
        <label>容差 <input type="number" class="num-input" data-f="tol" data-i="${idx}" value="${t.tolDeg.toFixed(1)}" step="1" min="5" max="179" />°</label>
        <label>输出Eul(X/Y/Z)
          <input type="number" class="num-input" data-f="eox" data-i="${idx}" value="${t.eoDeg[0].toFixed(1)}" step="1" />
          <input type="number" class="num-input" data-f="eoy" data-i="${idx}" value="${t.eoDeg[1].toFixed(1)}" step="1" />
          <input type="number" class="num-input" data-f="eoz" data-i="${idx}" value="${t.eoDeg[2].toFixed(1)}" step="1" />
        </label>
      </div>
    `;
    box.appendChild(div);
  });

  box.querySelectorAll('button[data-del]').forEach(btn => {
    btn.addEventListener('click', () => {
      const i = parseInt(btn.dataset.del, 10);
      if (rule.triggers.length <= 1) {
        showToast('至少保留 1 条 Trigger');
        return;
      }
      rule.triggers.splice(i, 1);
      renderVrdAuditStrip();
      renderTriggerEditor();
      drawVrdCurve();
    });
  });

  box.querySelectorAll('input[data-f]').forEach(inp => {
    inp.addEventListener('change', () => {
      const i = parseInt(inp.dataset.i, 10);
      const t = rule.triggers[i];
      const v = parseFloat(inp.value);
      if (!Number.isFinite(v)) return;
      if (inp.dataset.f === 'tol') t.tolDeg = clamp(v, 5, 179);
      else if (inp.dataset.f === 'eox') { t.eoDeg[0] = v; syncTriggerFromEulers(t); }
      else if (inp.dataset.f === 'eoy') { t.eoDeg[1] = v; syncTriggerFromEulers(t); }
      else if (inp.dataset.f === 'eoz') { t.eoDeg[2] = v; syncTriggerFromEulers(t); }
      renderVrdAuditStrip();
      drawVrdCurve();
    });
  });
}

// =========================================================================
// Jigglebone 调参面板逻辑
// =========================================================================
function buildJiggleGroups() {
  const all = Array.from(state.jiggleByBone.values());
  const groups = [
    { key: 'skirt_all',  label: '全部裙摆',     filter: r => r.category === 'skirt' },
    { key: 'skirt_d1',   label: '裙摆-第1节',   filter: r => r.category === 'skirt' && r.depth === 1 },
    { key: 'skirt_d2',   label: '裙摆-第2节+',  filter: r => r.category === 'skirt' && r.depth >= 2 },
    { key: 'skirt_f',    label: '裙摆-前片',    filter: r => r.category === 'skirt' && r.zone === 'front' },
    { key: 'skirt_s',    label: '裙摆-侧片',    filter: r => r.category === 'skirt' && r.zone === 'side' },
    { key: 'skirt_b',    label: '裙摆-后片',    filter: r => r.category === 'skirt' && r.zone === 'back' },
    { key: 'hair',       label: '头发/马尾',    filter: r => r.category === 'hair' },
    { key: 'accessory',  label: '饰品/飘带',    filter: r => r.category === 'accessory' || r.category === 'chest' || r.category === 'other' },
    { key: 'all',        label: '全部飘骨',     filter: () => true },
    { key: 'single',     label: '仅当前单骨',   filter: null },
  ];
  return groups.map(g => ({
    ...g,
    count: g.filter ? all.filter(g.filter).length : 1,
  })).filter(g => g.key === 'single' || g.count > 0);
}

function getJiggleTargetRules() {
  const all = Array.from(state.jiggleByBone.values());
  if (state.jiggleGroupKey === 'single') {
    const out = [];
    const r = state.jiggleByBone.get(state.selectedJiggleBone);
    if (r) {
      out.push(r);
      if (state.jiggleMirror) {
        const m = state.mirrorJigMap.get(r.boneIndex);
        if (m !== undefined && state.jiggleByBone.has(m)) out.push(state.jiggleByBone.get(m));
      }
    }
    return out;
  }
  const grp = buildJiggleGroups().find(g => g.key === state.jiggleGroupKey);
  return grp && grp.filter ? all.filter(grp.filter) : all;
}

function refreshJiggleSelectors() {
  const chipBox = $('jiggleGroupChips');
  const groups = buildJiggleGroups();
  if (!groups.some(g => g.key === state.jiggleGroupKey)) {
    state.jiggleGroupKey = groups.length > 0 ? groups[0].key : 'all';
  }
  chipBox.innerHTML = '';
  for (const g of groups) {
    const btn = document.createElement('button');
    btn.className = `chip ${g.key === state.jiggleGroupKey ? 'active' : ''}`;
    btn.dataset.jgrp = g.key;
    btn.textContent = g.key === 'single' ? g.label : `${g.label} (${g.count})`;
    btn.addEventListener('click', () => {
      state.jiggleGroupKey = g.key;
      chipBox.querySelectorAll('.chip').forEach(c => c.classList.toggle('active', c.dataset.jgrp === g.key));
      syncJiggleSlidersFromTarget();
    });
    chipBox.appendChild(btn);
  }

  const sel = $('jiggleBoneSelect');
  sel.innerHTML = '';
  const all = Array.from(state.jiggleByBone.values());
  for (const r of all) {
    const opt = document.createElement('option');
    opt.value = String(r.boneIndex);
    opt.textContent = `${r.boneName} [${r.category}·d${r.depth}·${r.zone}]`;
    sel.appendChild(opt);
  }
  state.selectedJiggleBone = all.length > 0 ? all[0].boneIndex : -1;
  if (state.selectedJiggleBone >= 0) sel.value = String(state.selectedJiggleBone);

  syncJiggleSlidersFromTarget();
}

function syncJiggleSlidersFromTarget() {
  const targets = getJiggleTargetRules();
  $('jiggleGroupCount').textContent = `${targets.length} 根已选`;
  if (targets.length === 0) return;

  // 显示组内均值（或首骨参数）
  const avg = (fn) => targets.reduce((s, r) => s + fn(r.params), 0) / targets.length;
  const p0 = targets[0].params;

  const length = avg(p => p.length);
  const mass = avg(p => p.tipMass);
  const yk = avg(p => p.yawStiffness);
  const yd = avg(p => p.yawDamping);
  const pk = avg(p => p.pitchStiffness);
  const pd = avg(p => p.pitchDamping);
  const ang = avg(p => p.angleLimitDeg ?? (p.angleLimit * RAD2DEG));
  const ak = avg(p => p.alongStiffness);
  const ad = avg(p => p.alongDamping);

  $('jgLength').value = length.toFixed(1); $('valJgLength').textContent = length.toFixed(1);
  $('jgMass').value = mass.toFixed(1); $('valJgMass').textContent = mass.toFixed(1);
  $('jgStiff').value = Math.round(yk); $('valJgStiff').textContent = String(Math.round(yk));
  $('jgDamp').value = yd.toFixed(1); $('valJgDamp').textContent = yd.toFixed(1);
  $('jgPitchStiff').value = Math.round(pk); $('valJgPitchStiff').textContent = String(Math.round(pk));
  $('jgPitchDamp').value = pd.toFixed(1); $('valJgPitchDamp').textContent = pd.toFixed(1);
  $('jgAngle').value = Math.round(ang); $('valJgAngle').textContent = `${Math.round(ang)}°`;
  $('jgAlongStiff').value = Math.round(ak); $('valJgAlongStiff').textContent = String(Math.round(ak));
  $('jgAlongDamp').value = ad.toFixed(1); $('valJgAlongDamp').textContent = ad.toFixed(1);

  const flags = p0.flags | 0;
  $('jgLockLen').checked = Boolean(flags & JIGGLE_HAS_LENGTH_CONSTRAINT);
  $('jgEnAngle').checked = Boolean(flags & JIGGLE_HAS_ANGLE_CONSTRAINT);
  const hasOneWay = Boolean(flags & (JIGGLE_HAS_YAW_CONSTRAINT | JIGGLE_HAS_PITCH_CONSTRAINT));
  $('jgEnOneWay').checked = hasOneWay;
  $('oneWayBox').classList.toggle('hidden', !hasOneWay);
  if (hasOneWay) {
    const outM = p0._oneWayOutDeg ?? Math.max(Math.abs(p0.minYawDeg || 0), Math.abs(p0.maxYawDeg || 0), Math.abs(p0.minPitchDeg || 0), Math.abs(p0.maxPitchDeg || 0), 24);
    const inM = p0._oneWayInDeg ?? 4;
    const sideM = p0._oneWaySideDeg ?? 16;
    $('jgOutMax').value = String(Math.round(clamp(outM, 10, 45))); $('valJgOutMax').textContent = `${Math.round(clamp(outM, 10, 45))}°`;
    $('jgInMax').value = String(Math.round(clamp(inM, 0, 20))); $('valJgInMax').textContent = `${Math.round(clamp(inM, 0, 20))}°`;
    $('jgSideMax').value = String(Math.round(clamp(sideM, 5, 35))); $('valJgSideMax').textContent = `${Math.round(clamp(sideM, 5, 35))}°`;
  }
}

/**
 * 依据骨骼局部 Left(+X)/Up(+Y) 对径向朝外方向的点积 outwardLocal=[ox, oy]，
 * 为单根 Jigglebone 全自动写入精确的 Source 1 单向防回穿 yaw_constraint 与 pitch_constraint！
 */
function applyOneWayConstraintToBone(rule, outMaxDeg, inMaxDeg, sideMaxDeg) {
  const p = rule.params;
  const [ox, oy] = rule.outwardLocal || [0.0, 1.0];
  const aox = Math.min(1.0, Math.abs(ox));
  const aoy = Math.min(1.0, Math.abs(oy));

  // 当轴与径向重合(|o|=1)时，朝外给 outMaxDeg、朝内锁死 inMaxDeg；与径向正交(|o|=0)时给切向对称 ±sideMaxDeg
  const yawPosLim = ox >= 0 ? (sideMaxDeg + (outMaxDeg - sideMaxDeg) * aox) : (sideMaxDeg + (inMaxDeg - sideMaxDeg) * aox);
  const yawNegLim = ox >= 0 ? (sideMaxDeg + (inMaxDeg - sideMaxDeg) * aox) : (sideMaxDeg + (outMaxDeg - sideMaxDeg) * aox);
  const pitchPosLim = oy >= 0 ? (sideMaxDeg + (outMaxDeg - sideMaxDeg) * aoy) : (sideMaxDeg + (inMaxDeg - sideMaxDeg) * aoy);
  const pitchNegLim = oy >= 0 ? (sideMaxDeg + (inMaxDeg - sideMaxDeg) * aoy) : (sideMaxDeg + (outMaxDeg - sideMaxDeg) * aoy);

  p.minYawDeg = -yawNegLim;
  p.maxYawDeg = yawPosLim;
  p.minYaw = p.minYawDeg * DEG2RAD;
  p.maxYaw = p.maxYawDeg * DEG2RAD;

  p.minPitchDeg = -pitchNegLim;
  p.maxPitchDeg = pitchPosLim;
  p.minPitch = p.minPitchDeg * DEG2RAD;
  p.maxPitch = p.maxPitchDeg * DEG2RAD;

  p._oneWayOutDeg = outMaxDeg;
  p._oneWayInDeg = inMaxDeg;
  p._oneWaySideDeg = sideMaxDeg;
  p.flags = (p.flags | 0) | JIGGLE_HAS_YAW_CONSTRAINT | JIGGLE_HAS_PITCH_CONSTRAINT;
}

function applyJiggleSlidersToTarget() {
  const targets = getJiggleTargetRules();
  const length = parseFloat($('jgLength').value);
  const tipMass = parseFloat($('jgMass').value);
  const yk = parseFloat($('jgStiff').value);
  const yd = parseFloat($('jgDamp').value);
  const pk = state.syncYawPitch ? yk : parseFloat($('jgPitchStiff').value);
  const pd = state.syncYawPitch ? yd : parseFloat($('jgPitchDamp').value);
  const angDeg = parseFloat($('jgAngle').value);
  const ak = parseFloat($('jgAlongStiff').value);
  const ad = parseFloat($('jgAlongDamp').value);
  const lockLen = $('jgLockLen').checked;
  const enAngle = $('jgEnAngle').checked;
  const enOneWay = $('jgEnOneWay').checked;
  const outMaxDeg = parseFloat($('jgOutMax').value);
  const inMaxDeg = parseFloat($('jgInMax').value);
  const sideMaxDeg = parseFloat($('jgSideMax').value);

  $('oneWayBox').classList.toggle('hidden', !enOneWay);
  $('valJgLength').textContent = length.toFixed(1);
  $('valJgMass').textContent = tipMass.toFixed(1);
  $('valJgStiff').textContent = String(Math.round(yk));
  $('valJgDamp').textContent = yd.toFixed(1);
  $('valJgPitchStiff').textContent = String(Math.round(pk));
  $('valJgPitchDamp').textContent = pd.toFixed(1);
  $('valJgAngle').textContent = `${Math.round(angDeg)}°`;
  $('valJgAlongStiff').textContent = String(Math.round(ak));
  $('valJgAlongDamp').textContent = ad.toFixed(1);
  $('valJgOutMax').textContent = `${Math.round(outMaxDeg)}°`;
  $('valJgInMax').textContent = `${Math.round(inMaxDeg)}°`;
  $('valJgSideMax').textContent = `${Math.round(sideMaxDeg)}°`;

  for (const r of targets) {
    const p = r.params;
    p.length = length;
    p.tipMass = tipMass;
    p.yawStiffness = yk;
    p.yawDamping = yd;
    p.pitchStiffness = pk;
    p.pitchDamping = pd;
    p.alongStiffness = ak;
    p.alongDamping = ad;
    p.angleLimitDeg = angDeg;
    p.angleLimit = angDeg * DEG2RAD;
    let fl = (p.flags | 0) | JIGGLE_IS_FLEXIBLE;
    if (lockLen) fl |= JIGGLE_HAS_LENGTH_CONSTRAINT; else fl &= ~JIGGLE_HAS_LENGTH_CONSTRAINT;
    if (enAngle && angDeg > 0.1) fl |= JIGGLE_HAS_ANGLE_CONSTRAINT; else fl &= ~JIGGLE_HAS_ANGLE_CONSTRAINT;
    if (!enOneWay) fl &= ~(JIGGLE_HAS_YAW_CONSTRAINT | JIGGLE_HAS_PITCH_CONSTRAINT);
    p.flags = fl;
    if (enOneWay) {
      applyOneWayConstraintToBone(r, outMaxDeg, inMaxDeg, sideMaxDeg);
    }
  }
}

/**
 * 一键「全身 MMD 轻盈飘动方案」：
 *   1. 自动将原厂出厂参数存为快照 A；
 *   2. 对裙摆 VRD 升级 84° 宽容差 + 6° 极小死区丝滑跟腿；
 *   3. 对裙摆第1节/第2节施加轻纱相位差梯度 + 单向防回穿限角（向外 24~28°、向内锁死 4~5°）；
 *   4. 对后背长飘带/丝带、长辫/长发、刘海与小饰品施加柔性梯度去发胶；
 *   5. 自动将全套 MMD 方案存为快照 B，方便一键切 A/B 对比！
 */
function applyMmdFullPreset() {
  if (!state.meta || !state.origVrdRules) return;

  // 1. 快照 A 留存原厂出厂基线
  state.snapshotA = {
    vrd: deepClone(state.origVrdRules),
    jig: deepClone(state.origJiggleRules),
  };
  $('btnLoadA').disabled = false;

  // 2. 裙摆 VRD 丝滑化：采用真正 88° 宽容差 5T Manuka 3D 结构（在蹲走 47° 大腿外展+自转下 0 脱靶、零跳变！）
  for (const r of getSkirtVrdRules()) {
    const orig = state.origVrdByBone.get(r.boneIndex) || r;
    const o90 = probeOrigLiftAt(orig, 90);
    const o125 = probeOrigLiftAt(orig, 125);
    if (o90 < 3.0 && o125 < 3.0) continue; // 静态占位骨不动
    const target90 = clamp(Math.max(o90, r.zone === 'front' ? 60 : o90), 8, 80);
    const target125 = clamp(Math.max(o125, target90 + 10), target90, 88);
    r.triggers = generateManukaVrdTriggers(r, state.pelvisStandR3, {
      toleranceDeg: 88,
      deadzoneDeg: 0,
      lift45Deg: target90 * 0.5,
      lift90Deg: target90,
      liftCrouchAbdDeg: target90 * 0.94,
      enableHighCrouch125: true,
      lift125Deg: target125,
      enableNeutralAnchor: true,
      enableBackAnchor: false,
      backLiftDeg: 0,
      axisTiltDeg: 0,
      outPushInch: r.zone === 'front' ? 0.5 : 0.0,
    });
  }

  // 3. 全身 46 根 Jigglebone 分部位 MMD 轻盈化梯度
  for (const r of state.jiggleByBone.values()) {
    const p = r.params;
    const low = r.boneName.toLowerCase();
    const d = r.depth || 1;
    const baseFlags = JIGGLE_IS_FLEXIBLE | JIGGLE_HAS_ANGLE_CONSTRAINT | JIGGLE_HAS_LENGTH_CONSTRAINT;

    if (r.category === 'skirt') {
      if (d === 1) {
        p.length = 19.0; p.tipMass = 1.8;
        p.yawStiffness = p.pitchStiffness = 74.0;
        p.yawDamping = p.pitchDamping = 9.0;
        p.alongStiffness = 0.0; p.alongDamping = 10.0;
        p.angleLimitDeg = 22.0; p.angleLimit = 22.0 * DEG2RAD;
        p.flags = baseFlags;
        applyOneWayConstraintToBone(r, 24, 4, 14);
      } else {
        // 第 2 节+ 下摆更轻软，与第 1 节形成 MMD 标志性二级涟漪滞后波浪！
        p.length = 18.0; p.tipMass = 1.5;
        p.yawStiffness = p.pitchStiffness = 48.0;
        p.yawDamping = p.pitchDamping = 6.2;
        p.alongStiffness = 0.0; p.alongDamping = 8.0;
        p.angleLimitDeg = 26.0; p.angleLimit = 26.0 * DEG2RAD;
        p.flags = baseFlags;
        applyOneWayConstraintToBone(r, 28, 5, 18);
      }
    } else if (low.includes('backrib') || low.includes('ribbon')) {
      // 后背 4 节丝绸长飘带：越往末端越软越飘逸，跑停与转身拉出丝绸拖尾！
      const kArr = [62, 46, 34, 24];
      const cArr = [7.4, 6.0, 4.9, 4.0];
      const lArr = [11.0, 11.5, 12.0, 10.5];
      const aArr = [20, 26, 32, 38];
      const idx = clamp(d - 1, 0, 3);
      p.length = lArr[idx]; p.tipMass = 1.2;
      p.yawStiffness = p.pitchStiffness = kArr[idx];
      p.yawDamping = p.pitchDamping = cArr[idx];
      p.alongStiffness = 0.0; p.alongDamping = 8.0;
      p.angleLimitDeg = aArr[idx]; p.angleLimit = aArr[idx] * DEG2RAD;
      p.flags = baseFlags;
    } else if (r.category === 'hair') {
      if (low.includes('bang')) {
        p.length = 5.5; p.tipMass = 1.0;
        p.yawStiffness = p.pitchStiffness = 105.0;
        p.yawDamping = p.pitchDamping = 10.5;
        p.angleLimitDeg = 16.0; p.angleLimit = 16.0 * DEG2RAD;
        p.flags = baseFlags;
      } else {
        // 麻花辫/双马尾多节去发胶梯度
        const kArr = [68, 54, 42, 32];
        const cArr = [7.8, 6.4, 5.2, 4.4];
        const lArr = [6.5, 7.0, 7.5, 7.5];
        const aArr = [18, 22, 26, 30];
        const idx = clamp(d - 1, 0, 3);
        p.length = lArr[idx]; p.tipMass = 1.4;
        p.yawStiffness = p.pitchStiffness = kArr[idx];
        p.yawDamping = p.pitchDamping = cArr[idx];
        p.alongStiffness = 0.0; p.alongDamping = 8.0;
        p.angleLimitDeg = aArr[idx]; p.angleLimit = aArr[idx] * DEG2RAD;
        p.flags = baseFlags;
      }
    } else if (r.category === 'accessory' || r.category === 'other') {
      p.length = Math.max(p.length, 5.5); p.tipMass = 1.2;
      p.yawStiffness = p.pitchStiffness = 105.0;
      p.yawDamping = p.pitchDamping = 10.5;
      p.angleLimitDeg = 20.0; p.angleLimit = 20.0 * DEG2RAD;
      p.flags = baseFlags;
    }
  }

  // 4. 快照 B 保存本套 MMD 轻盈方案
  state.snapshotB = {
    vrd: deepClone(Array.from(state.vrdByBone.values())),
    jig: deepClone(Array.from(state.jiggleByBone.values())),
  };
  $('btnLoadB').disabled = false;

  // 5. 刷新全部 UI 与曲线，重置物理立刻呈现效果
  updateVrdBoneSelectLabels();
  renderVrdAuditStrip();
  renderTriggerEditor();
  syncVrdSlidersFromCurrentRule(true);
  drawVrdCurve();
  syncJiggleSlidersFromTarget();
  jiggleSolver.reset();
  showToast('✨ 已应用全身 MMD 轻盈方案！已自动存为快照 B，点右上「切A(原厂) ↔ 切B(MMD)」秒速对比！', 4500);
}

function applyJigglePreset(presetName) {
  const targets = getJiggleTargetRules();
  if (presetName === 'original') {
    for (const r of targets) {
      const orig = state.origJiggleByBone.get(r.boneIndex);
      if (orig) r.params = deepClone(orig.params);
    }
    syncJiggleSlidersFromTarget();
    showToast(`已将 ${targets.length} 根飘骨恢复为模型原厂参数`);
    return;
  }

  const presets = {
    manuka:    { length: 20.0, tipMass: 1.0, yawStiffness: 80, yawDamping: 10.0, pitchStiffness: 80, pitchDamping: 10.0, alongStiffness: 0, alongDamping: 10.0, angleLimitDeg: 16 },
    pleated:   { length: 16.0, tipMass: 4.5, yawStiffness: 65, yawDamping: 9.0,  pitchStiffness: 65, pitchDamping: 9.0,  alongStiffness: 100, alongDamping: 0, angleLimitDeg: 18 },
    silk:      { length: 19.0, tipMass: 2.0, yawStiffness: 50, yawDamping: 6.5,  pitchStiffness: 50, pitchDamping: 6.5,  alongStiffness: 0, alongDamping: 8.0, angleLimitDeg: 24 },
    hair_soft: { length: 14.0, tipMass: 3.0, yawStiffness: 32, yawDamping: 5.0,  pitchStiffness: 32, pitchDamping: 5.0,  alongStiffness: 80, alongDamping: 4.0, angleLimitDeg: 32 },
  };
  const cfg = presets[presetName];
  if (!cfg) return;
  for (const r of targets) {
    Object.assign(r.params, cfg);
    r.params.angleLimit = cfg.angleLimitDeg * DEG2RAD;
    r.params.flags = (r.params.flags | 0) | JIGGLE_IS_FLEXIBLE | JIGGLE_HAS_ANGLE_CONSTRAINT | JIGGLE_HAS_LENGTH_CONSTRAINT;
  }
  syncJiggleSlidersFromTarget();
  showToast(`已对 ${targets.length} 根飘骨应用预设！`);
}

// =========================================================================
// 视口点击选骨
// =========================================================================
function handleViewportBonePick(bi) {
  if (state.vrdByBone.has(bi)) {
    switchMainTab('vrd');
    state.selectedVrdBone = bi;
    $('vrdBoneSelect').value = String(bi);
    state.vrdScope = 'single';
    document.querySelectorAll('#vrdScopeChips .chip').forEach(c => c.classList.toggle('active', c.dataset.scope === 'single'));
    renderVrdAuditStrip();
    renderTriggerEditor();
    drawVrdCurve();
    showToast(`已选中 VRD 骨：${state.vrdByBone.get(bi).boneName}`);
  } else if (state.jiggleByBone.has(bi)) {
    switchMainTab('jiggle');
    state.selectedJiggleBone = bi;
    $('jiggleBoneSelect').value = String(bi);
    state.jiggleGroupKey = 'single';
    document.querySelectorAll('#jiggleGroupChips .chip').forEach(c => c.classList.toggle('active', c.dataset.jgrp === 'single'));
    syncJiggleSlidersFromTarget();
    showToast(`已选中飘骨：${state.jiggleByBone.get(bi).boneName}`);
  }
}

function switchMainTab(tab) {
  state.activeTab = tab;
  document.querySelectorAll('.main-tabs .tab-btn').forEach(b => b.classList.toggle('active', b.dataset.tab === tab));
  document.querySelectorAll('.inspector-pane .tab-content').forEach(c => c.classList.toggle('active', c.id === `tab-${tab}`));
  if (tab === 'vrd') drawVrdCurve();
}

function updatePlayButton() {
  $('btnPlayPause').textContent = state.playing ? '⏸ 暂停' : '▶ 播放';
}

// =========================================================================
// 事件绑定
// =========================================================================
function bindGlobalEvents() {
  // 主 Tab 切换
  document.querySelectorAll('.main-tabs .tab-btn').forEach(btn => {
    btn.addEventListener('click', () => switchMainTab(btn.dataset.tab));
  });

  // 模型切换
  $('modelSelect').addEventListener('change', (e) => loadWorkspaceModel(e.target.value));
  $('vpkMdlSelect').addEventListener('change', (e) => {
    if (!state.meta) return;
    loadCustomModel(state.meta.sourcePath, state.meta.vrdPath, state.meta.jigglePath, e.target.value);
  });

  // 动作切换与 2322 动作搜索
  $('animSelect').addEventListener('change', async (e) => {
    const obj = JSON.parse(e.target.value);
    try { await loadAnimation(obj.id, obj.frame); } catch (err) { showToast(err.message); }
  });
  $('animSearch').addEventListener('change', async (e) => {
    const val = e.target.value.trim();
    if (!val) return;
    try {
      await loadAnimation(val, null);
      showToast(`已切换动作：${val}`);
    } catch (err) {
      showToast(`未找到动作：${val}`);
    }
  });

  // 材质视图模式
  document.querySelectorAll('#viewModeGroup .seg-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('#viewModeGroup .seg-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      viewport.applyViewMode(btn.dataset.mode);
    });
  });

  $('rngSkirtOpacity').addEventListener('input', (e) => {
    const v = parseFloat(e.target.value);
    $('valSkirtOpacity').textContent = `${Math.round(v * 100)}%`;
    viewport.setSkirtOpacity(v);
  });

  $('chkSkeleton').addEventListener('change', (e) => viewport.setOverlayOptions({ showSkeleton: e.target.checked }));
  $('chkCones').addEventListener('change', (e) => viewport.setOverlayOptions({ showCones: e.target.checked }));
  $('chkIK').addEventListener('change', async (e) => {
    state.useIK = e.target.checked;
    if (state.meta) await loadAnimation(state.currentAnimId, state.currentAnimFixedFrame);
  });
  $('chkNoAlign').addEventListener('change', (e) => {
    state.strictNoAlign = e.target.checked;
    drawVrdCurve();
  });
  $('simFpsSelect').addEventListener('change', (e) => {
    state.simFps = parseInt(e.target.value, 10) || 60;
    jiggleSolver.reset();
    showToast(`物理求解步长已切换为 ${state.simFps} FPS`);
  });

  // 快捷机位
  document.querySelectorAll('.cam-btns button').forEach(btn => {
    btn.addEventListener('click', () => viewport.setCameraPreset(btn.dataset.cam));
  });

  // 播放与时间轴
  $('btnPlayPause').addEventListener('click', () => {
    state.playing = !state.playing;
    updatePlayButton();
  });
  $('btnPrevFrame').addEventListener('click', () => {
    if (!state.anim) return;
    state.playing = false; updatePlayButton();
    const f = (Math.floor(state.animTimeSec * state.anim.fps) - 1 + state.anim.frameCount) % state.anim.frameCount;
    state.animTimeSec = f / state.anim.fps;
    $('timelineSlider').value = String(f);
    $('frameLabel').textContent = `${f} / ${state.anim.frameCount}`;
  });
  $('btnNextFrame').addEventListener('click', () => {
    if (!state.anim) return;
    state.playing = false; updatePlayButton();
    const f = (Math.floor(state.animTimeSec * state.anim.fps) + 1) % state.anim.frameCount;
    state.animTimeSec = f / state.anim.fps;
    $('timelineSlider').value = String(f);
    $('frameLabel').textContent = `${f} / ${state.anim.frameCount}`;
  });
  $('playSpeedSelect').addEventListener('change', (e) => { state.playSpeed = parseFloat(e.target.value); });
  $('timelineSlider').addEventListener('input', (e) => {
    if (!state.anim) return;
    state.playing = false; updatePlayButton();
    const f = parseFloat(e.target.value);
    state.animTimeSec = f / Math.max(1, state.anim.fps);
    $('frameLabel').textContent = `${Math.round(f)} / ${state.anim.frameCount}`;
  });

  // 惯性冲击控制
  $('rngMoveSpeed').addEventListener('input', (e) => {
    state.targetMoveSpeed = parseFloat(e.target.value);
    $('valMoveSpeed').textContent = `${Math.round(state.targetMoveSpeed)} in/s`;
  });
  $('btnBrake').addEventListener('click', () => {
    // 若当前静止，先瞬间给 240 in/s 奔跑惯性再立刻急刹，或者从当前速度急刹！
    if (Math.abs(state.curMoveSpeed) < 30) {
      // 给全部飘骨一个真实的向前急停惯性速度脉冲 (Source 正面 = -Y)
      const fwdX = Math.sin(state.entityYaw) * 180;
      const fwdY = -Math.cos(state.entityYaw) * 180;
      for (const st of jiggleSolver.states.values()) {
        st.tipVel[0] += fwdX;
        st.tipVel[1] += fwdY;
      }
      showToast('⚡ 已施加奔跑急停惯性冲量！');
    } else {
      state.targetMoveSpeed = 0;
      state.curMoveSpeed = 0;
      $('rngMoveSpeed').value = '0';
      $('valMoveSpeed').textContent = '0 in/s';
      showToast('⚡ 瞬间急停刹车！观察裙摆回弹波浪');
    }
  });
  $('btnSnapTurn').addEventListener('click', () => {
    state.turnRemaining += Math.PI;
  });
  $('btnShake').addEventListener('click', () => {
    state.shakeTime = 0.85;
  });
  $('rngWind').addEventListener('input', (e) => {
    state.windStrength = parseFloat(e.target.value);
    $('valWind').textContent = String(Math.round(state.windStrength));
  });
  $('btnResetPhys').addEventListener('click', () => {
    resetPhysicsState();
    showToast('已重置物理与实体朝向');
  });

  // A/B 快照对比与一键恢复原厂
  const captureSnap = () => ({
    vrd: deepClone(Array.from(state.vrdByBone.values())),
    jig: deepClone(Array.from(state.jiggleByBone.values())),
  });
  const restoreSnap = (snap, label) => {
    if (!snap) return;
    state.vrdByBone.clear();
    for (const r of deepClone(snap.vrd)) state.vrdByBone.set(r.boneIndex, r);
    state.jiggleByBone.clear();
    for (const r of deepClone(snap.jig)) state.jiggleByBone.set(r.boneIndex, r);
    updateVrdBoneSelectLabels();
    renderVrdAuditStrip();
    renderTriggerEditor();
    syncVrdSlidersFromCurrentRule(true);
    drawVrdCurve();
    syncJiggleSlidersFromTarget();
    showToast(`已切换到${label}`);
  };
  $('btnSaveA').addEventListener('click', () => { state.snapshotA = captureSnap(); $('btnLoadA').disabled = false; showToast('已保存当前参数到快照 A'); });
  $('btnLoadA').addEventListener('click', () => restoreSnap(state.snapshotA, '快照 A'));
  $('btnSaveB').addEventListener('click', () => { state.snapshotB = captureSnap(); $('btnLoadB').disabled = false; showToast('已保存当前参数到快照 B'); });
  $('btnLoadB').addEventListener('click', () => restoreSnap(state.snapshotB, '快照 B'));
  $('btnResetAll').addEventListener('click', () => {
    if (!state.origVrdRules) return;
    restoreSnap({ vrd: state.origVrdRules, jig: state.origJiggleRules }, '模型原厂出厂参数');
  });

  // 打开外部模型模态框 & VPK 拖拽上传
  $('btnOpenCustom').addEventListener('click', () => $('customModal').classList.remove('hidden'));
  $('btnCloseModal').addEventListener('click', () => $('customModal').classList.add('hidden'));
  $('btnLoadCustomPath').addEventListener('click', () => {
    const p = $('inpCustomPath').value.trim();
    if (!p) { showToast('请输入 .vpk 或 .mdl 本地路径'); return; }
    loadCustomModel(p, $('inpCustomVrd').value.trim(), $('inpCustomJig').value.trim());
  });

  const uploadVpkFile = async (file) => {
    if (!file) return;
    $('customModal').classList.add('hidden');
    setLoading(true, `正在上传并解析 ${file.name}...`);
    try {
      const resp = await fetch('/api/model/upload_vpk', {
        method: 'POST',
        headers: { 'X-Filename': encodeURIComponent(file.name) },
        body: file,
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || `HTTP ${resp.status}`);
      await activateLoadedModel(data);
    } catch (err) {
      showToast(`上传失败：${err.message}`, 4500);
    } finally {
      setLoading(false);
    }
  };
  $('inpUploadVpk').addEventListener('change', (e) => uploadVpkFile(e.target.files[0]));
  const dz = $('vpkDropZone');
  dz.addEventListener('dragover', (e) => { e.preventDefault(); dz.classList.add('dragover'); });
  dz.addEventListener('dragleave', () => dz.classList.remove('dragover'));
  dz.addEventListener('drop', (e) => {
    e.preventDefault();
    dz.classList.remove('dragover');
    if (e.dataTransfer.files.length > 0) uploadVpkFile(e.dataTransfer.files[0]);
  });
}

function bindVrdEvents() {
  // 作用范围芯片
  document.querySelectorAll('#vrdScopeChips .chip').forEach(btn => {
    btn.addEventListener('click', () => {
      state.vrdScope = btn.dataset.scope;
      document.querySelectorAll('#vrdScopeChips .chip').forEach(c => c.classList.toggle('active', c === btn));
      // 切换到前/侧/后分组时，若当前预览骨不在该分组，自动切到该分组首骨并同步滑块！
      const targets = getVrdTargetRules();
      if (targets.length > 0 && !targets.some(r => r.boneIndex === state.selectedVrdBone)) {
        state.selectedVrdBone = targets[0].boneIndex;
        $('vrdBoneSelect').value = String(state.selectedVrdBone);
        renderVrdAuditStrip();
        renderTriggerEditor();
        syncVrdSlidersFromCurrentRule(false);
        drawVrdCurve();
      }
    });
  });

  $('chkVrdMirror').addEventListener('change', (e) => { state.vrdMirror = e.target.checked; });
  $('vrdBoneSelect').addEventListener('change', (e) => {
    state.selectedVrdBone = parseInt(e.target.value, 10);
    renderVrdAuditStrip();
    renderTriggerEditor();
    syncVrdSlidersFromCurrentRule(false);
    drawVrdCurve();
  });

  // 子标签切换
  document.querySelectorAll('#vrdSubTabs .sub-tab').forEach(btn => {
    btn.addEventListener('click', () => {
      const sub = btn.dataset.sub;
      document.querySelectorAll('#vrdSubTabs .sub-tab').forEach(b => b.classList.toggle('active', b === btn));
      document.querySelectorAll('#tab-vrd .sub-panel').forEach(p => p.classList.toggle('active', p.id === `vrd-sub-${sub}`));
      if (sub === 'triggers') renderTriggerEditor();
    });
  });

  // Manuka 配方滑块与开关
  for (const id of ['mkTol', 'mkLift45', 'mkLift90', 'mkLiftAbd', 'mkLift125', 'mkBackLift', 'mkDeadzone', 'mkAxisTilt', 'mkOutPush']) {
    $(id).addEventListener('input', () => applyManukaGeneratorToScope(false));
  }
  for (const id of ['mkEnNeutral', 'mkEn125', 'mkEnBack']) {
    $(id).addEventListener('change', () => applyManukaGeneratorToScope(false));
  }

  // Manuka 配方预设
  document.querySelectorAll('[data-vrd-preset]').forEach(btn => {
    btn.addEventListener('click', () => {
      const p = btn.dataset.vrdPreset;
      if (p === 'manuka_90') {
        $('mkTol').value = 90; $('mkLift45').value = 31; $('mkLift90').value = 62; $('mkLiftAbd').value = 58;
        $('mkLift125').value = 62; $('mkBackLift').value = 0; $('mkDeadzone').value = 0;
        $('mkAxisTilt').value = 0; $('mkOutPush').value = 0;
        $('mkEnNeutral').checked = true; $('mkEn125').checked = false; $('mkEnBack').checked = false;
      } else if (p === 'high_crouch') {
        $('mkTol').value = 88; $('mkLift45').value = 28; $('mkLift90').value = 64; $('mkLiftAbd').value = 60;
        $('mkLift125').value = 84; $('mkBackLift').value = 0; $('mkDeadzone').value = 8;
        $('mkAxisTilt').value = 0; $('mkOutPush').value = 0.8;
        $('mkEnNeutral').checked = true; $('mkEn125').checked = true; $('mkEnBack').checked = true;
      } else if (p === 'gentle') {
        $('mkTol').value = 90; $('mkLift45').value = 18; $('mkLift90').value = 45; $('mkLiftAbd').value = 42;
        $('mkLift125').value = 58; $('mkBackLift').value = 0; $('mkDeadzone').value = 10;
        $('mkAxisTilt').value = 0; $('mkOutPush').value = 0;
        $('mkEnNeutral').checked = true; $('mkEn125').checked = true; $('mkEnBack').checked = true;
      }
      applyManukaGeneratorToScope(true);
      showToast('已应用 VRD 配方并实时刷新！');
    });
  });

  $('btnVrdRestoreScope').addEventListener('click', () => {
    const targets = getVrdTargetRules();
    for (const r of targets) {
      const orig = state.origVrdByBone.get(r.boneIndex);
      if (orig) r.triggers = deepClone(orig.triggers);
    }
    updateVrdBoneSelectLabels();
    renderVrdAuditStrip();
    renderTriggerEditor();
    syncVrdSlidersFromCurrentRule(true);
    drawVrdCurve();
    showToast(`已恢复 ${targets.length} 根骨骼的原始 VRD 并同步滑块`);
  });

  // 倍率缩放与分段偏置（原厂无损微调）
  for (const id of ['scLift', 'scBias', 'scRunBias', 'scCrouchBias', 'scHighBias', 'scTol', 'scPos']) {
    $(id).addEventListener('input', applyScaleToScope);
  }
  $('btnResetScale').addEventListener('click', () => {
    $('scLift').value = $('scTol').value = $('scPos').value = '1.0';
    $('scBias').value = $('scRunBias').value = $('scCrouchBias').value = $('scHighBias').value = '0';
    applyScaleToScope();
  });

  // 捕获当前帧大腿姿态为新 Trigger
  $('btnCaptureTrig').addEventListener('click', () => {
    const rule = state.vrdByBone.get(state.selectedVrdBone);
    if (!rule || !state.lastLocalQ.length) return;
    if (rule.triggers.length >= 32) {
      showToast('已达 32 Trigger 上限，请先删除冗余 Trigger');
      return;
    }
    const tol = parseFloat($('capTol').value) || 48;
    const lift = parseFloat($('capLift').value) || 55;
    const push = parseFloat($('capPush').value) || 0;
    const qc = state.lastLocalQ[rule.ctrlIndex];
    const trig = createCapturedTrigger(rule, qc, tol, lift, push, state.pelvisStandR3);
    rule.triggers.push(trig);

    // 若勾选左右对称，顺便把镜像骨也一起同步补上（用对侧大腿姿态）
    if (state.vrdMirror && state.mirrorVrdMap.has(rule.boneIndex)) {
      const mRule = state.vrdByBone.get(state.mirrorVrdMap.get(rule.boneIndex));
      if (mRule && mRule.triggers.length < 32) {
        const mqc = state.lastLocalQ[mRule.ctrlIndex];
        mRule.triggers.push(createCapturedTrigger(mRule, mqc, tol, lift, push, state.pelvisStandR3));
      }
    }
    renderVrdAuditStrip();
    renderTriggerEditor();
    drawVrdCurve();
    showToast(`已捕获当前帧姿态加入 ${rule.boneName}（共 ${rule.triggers.length}T）`);
  });
}

function bindJiggleEvents() {
  $('chkJigMirror').addEventListener('change', (e) => { state.jiggleMirror = e.target.checked; });
  $('jiggleBoneSelect').addEventListener('change', (e) => {
    state.selectedJiggleBone = parseInt(e.target.value, 10);
    if (state.jiggleGroupKey === 'single') syncJiggleSlidersFromTarget();
  });

  $('chkSyncYawPitch').addEventListener('change', (e) => {
    state.syncYawPitch = e.target.checked;
    $('rowPitchStiff').classList.toggle('hidden', state.syncYawPitch);
    $('rowPitchDamp').classList.toggle('hidden', state.syncYawPitch);
    if (state.syncYawPitch) applyJiggleSlidersToTarget();
  });

  for (const id of ['jgLength', 'jgMass', 'jgStiff', 'jgDamp', 'jgPitchStiff', 'jgPitchDamp', 'jgAngle', 'jgAlongStiff', 'jgAlongDamp', 'jgOutMax', 'jgInMax', 'jgSideMax']) {
    $(id).addEventListener('input', applyJiggleSlidersToTarget);
  }
  for (const id of ['jgLockLen', 'jgEnAngle', 'jgEnOneWay']) {
    $(id).addEventListener('change', applyJiggleSlidersToTarget);
  }

  $('btnApplyMmdFull').addEventListener('click', applyMmdFullPreset);
  document.querySelectorAll('#jigglePresets [data-jig-preset]').forEach(btn => {
    btn.addEventListener('click', () => applyJigglePreset(btn.dataset.jigPreset));
  });
}

function bindIoEvents() {
  const downloadText = (filename, text) => {
    const blob = new Blob([text], { type: 'text/plain;charset=utf-8' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = filename;
    a.click();
    URL.revokeObjectURL(a.href);
  };

  // 生成并审计 .vrd
  $('btnGenVrd').addEventListener('click', async () => {
    if (!state.meta) return;
    try {
      const res = await apiJson('/api/export/vrd', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          vrdRules: Array.from(state.vrdByBone.values()),
          onlyCategories: $('expVrdSkirtOnly').checked ? ['skirt'] : null,
          originalVrdPath: state.meta.vrdPath || '',
          mergeIntoOriginal: $('expVrdMerge').checked,
        }),
      });
      state.lastExportVrdText = res.text;
      $('txtExportVrd').value = res.text;
      $('btnCopyVrd').disabled = $('btnDlVrd').disabled = false;
      $('btnSaveVrd').disabled = !Boolean(state.meta.vrdPath);

      const box = $('vrdExportAudit');
      box.innerHTML = '';
      for (const a of res.audits) {
        const row = document.createElement('div');
        row.className = `audit-row ${a.ok ? 'ok' : 'bad'}`;
        row.innerHTML = `<span>${a.boneName} (${a.triggerCount}T · minDot=${a.minPairDot})</span><span>${a.ok ? '✓ 通过' : a.warnings[0]}</span>`;
        box.appendChild(row);
      }
      showToast(res.warningCount === 0
        ? `✓ .vrd 导出完成（${res.helperCount} 骨全部通过同半球审计）`
        : `⚠ .vrd 已生成，但有 ${res.warningCount} 骨存在编译警告！`, 3500);
    } catch (err) {
      showToast(`导出失败：${err.message}`, 4000);
    }
  });

  $('btnCopyVrd').addEventListener('click', async () => {
    await navigator.clipboard.writeText(state.lastExportVrdText);
    showToast('已复制 .vrd 文本到剪贴板');
  });
  $('btnDlVrd').addEventListener('click', () => {
    const fn = state.meta?.vrdPath ? state.meta.vrdPath.split(/[\\/]/).pop() : `${state.meta?.title || 'model'}.vrd`;
    downloadText(fn, state.lastExportVrdText);
  });
  $('btnSaveVrd').addEventListener('click', async () => {
    if (!state.meta?.vrdPath || !state.lastExportVrdText) return;
    if (!confirm(`确定将当前 .vrd 写回到：\n${state.meta.vrdPath}\n（后端会自动先创建时间戳 .bak 备份文件）？`)) return;
    try {
      const r = await apiJson('/api/save_file', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ targetPath: state.meta.vrdPath, content: state.lastExportVrdText }),
      });
      showToast(`已安全写回！原文件已备份为 ${r.backupPath.split(/[\\/]/).pop()}`, 4500);
    } catch (err) {
      showToast(`写回失败：${err.message}`, 4500);
    }
  });

  // 生成 jigglebone.qci
  $('btnGenJig').addEventListener('click', async () => {
    if (!state.meta) return;
    try {
      const res = await apiJson('/api/export/jiggle', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ jiggleRules: Array.from(state.jiggleByBone.values()) }),
      });
      state.lastExportJigText = res.text;
      $('txtExportJig').value = res.text;
      $('btnCopyJig').disabled = $('btnDlJig').disabled = false;
      $('btnSaveJig').disabled = !Boolean(state.meta.jigglePath);
      showToast(`✓ 已生成 jigglebone.qci（共 ${res.boneCount} 根飘骨）`);
    } catch (err) {
      showToast(`导出失败：${err.message}`, 4000);
    }
  });

  $('btnCopyJig').addEventListener('click', async () => {
    await navigator.clipboard.writeText(state.lastExportJigText);
    showToast('已复制 jigglebone.qci 到剪贴板');
  });
  $('btnDlJig').addEventListener('click', () => {
    const fn = state.meta?.jigglePath ? state.meta.jigglePath.split(/[\\/]/).pop() : 'jigglebone.qci';
    downloadText(fn, state.lastExportJigText);
  });
  $('btnSaveJig').addEventListener('click', async () => {
    if (!state.meta?.jigglePath || !state.lastExportJigText) return;
    if (!confirm(`确定将当前 jigglebone.qci 写回到：\n${state.meta.jigglePath}\n（后端会自动先创建时间戳 .bak 备份文件）？`)) return;
    try {
      const r = await apiJson('/api/save_file', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ targetPath: state.meta.jigglePath, content: state.lastExportJigText }),
      });
      showToast(`已安全写回！原文件已备份为 ${r.backupPath.split(/[\\/]/).pop()}`, 4500);
    } catch (err) {
      showToast(`写回失败：${err.message}`, 4500);
    }
  });

  // 热导入 .vrd
  $('btnImportVrd').addEventListener('click', async () => {
    const text = $('txtImport').value.trim();
    if (!text || !state.meta) return;
    try {
      const res = await apiJson('/api/import/vrd', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ modelId: state.meta.modelId, text }),
      });
      let applied = 0;
      for (const pr of res.rules) {
        const cur = state.vrdByBone.get(pr.boneIndex);
        if (cur) {
          cur.triggers = pr.triggers;
          applied++;
        }
      }
      renderVrdAuditStrip();
      renderTriggerEditor();
      drawVrdCurve();
      showToast(`已热注入 ${applied} 根 VRD 骨骼规则，实时生效！`);
    } catch (err) {
      showToast(`导入失败：${err.message}`, 4000);
    }
  });

  // 热导入 jigglebone.qci
  $('btnImportJig').addEventListener('click', async () => {
    const text = $('txtImport').value.trim();
    if (!text || !state.meta) return;
    try {
      const res = await apiJson('/api/import/jiggle', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text }),
      });
      let applied = 0;
      for (const r of state.jiggleByBone.values()) {
        if (res.paramsByBone[r.boneName]) {
          Object.assign(r.params, res.paramsByBone[r.boneName]);
          applied++;
        }
      }
      syncJiggleSlidersFromTarget();
      showToast(`已热注入 ${applied} 根 Jigglebone 参数，实时生效！`);
    } catch (err) {
      showToast(`导入失败：${err.message}`, 4000);
    }
  });
}

init();
