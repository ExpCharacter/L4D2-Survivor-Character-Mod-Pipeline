/**
 * 1:1 Valve Source 1 QuatInterpBone (VRD) 求解器 + 实时同半球审计 + 高层语义配方生成器
 * 严格对齐 remilia_foot_ik_kit.py (DoQuatInterpBone) 与 Manuka 宽容差丝滑配方。
 */
import {
  DEG2RAD, RAD2DEG, clamp, vec3Norm,
  quatNorm, quatDot, quatMul, quatAngleDeg,
  axisAngleToQuat, quatToMat3, mat3Mul, mat3Transpose, mat3ToQuat,
  quatToEulerXYZDeg, simulateNekomdlQuat,
} from './math_source.js';

/**
 * 1:1 执行 Valve DoQuatInterpBone（支持严格实机 NO_ALIGN 开关 + 诊断指标输出）
 * @param {object} rule - 单根 VRD 规则
 * @param {number[]} qc - 控制骨当前局部四元数 [w, x, y, z]
 * @param {boolean} strictNoAlign - true = 严格模拟实机 NO_ALIGN（不自动翻转反半球）
 * @returns {{ pos: number[], quat: number[], negW: number, alignDiffDeg: number, liftDeg: number, activeWeights: number[] }}
 */
export function evalVrdRule(rule, qc, strictNoAlign = true) {
  const triggers = rule.triggers;
  let qNo0 = 0, qNo1 = 0, qNo2 = 0, qNo3 = 0;
  let qAl0 = 0, qAl1 = 0, qAl2 = 0, qAl3 = 0;
  let px = 0, py = 0, pz = 0;
  let wTot = 0.0;
  let negW = 0.0;
  const activeWeights = new Array(triggers.length);

  for (let i = 0; i < triggers.length; i++) {
    const t = triggers[i];
    const qt = t.qt;
    const dot = Math.abs(clamp(
      qc[0] * qt[0] + qc[1] * qt[1] + qc[2] * qt[2] + qc[3] * qt[3],
      -1.0, 1.0
    ));
    const angRad = 2.0 * Math.acos(dot);
    const tolRad = Math.max(1e-4, t.tolDeg * DEG2RAD);
    const w = 1.0 - angRad / tolRad;
    if (w > 0.0) {
      activeWeights[i] = w;
      const qo = t.qo;
      if (wTot > 0.0 && (qNo0 * qo[0] + qNo1 * qo[1] + qNo2 * qo[2] + qNo3 * qo[3]) < 0.0) {
        negW += w;
      }
      qNo0 += w * qo[0]; qNo1 += w * qo[1]; qNo2 += w * qo[2]; qNo3 += w * qo[3];

      const signAl = (wTot > 0.0 && (qAl0 * qo[0] + qAl1 * qo[1] + qAl2 * qo[2] + qAl3 * qo[3]) < 0.0) ? -1.0 : 1.0;
      qAl0 += w * signAl * qo[0];
      qAl1 += w * signAl * qo[1];
      qAl2 += w * signAl * qo[2];
      qAl3 += w * signAl * qo[3];

      px += w * t.pos[0];
      py += w * t.pos[1];
      pz += w * t.pos[2];
      wTot += w;
    } else {
      activeWeights[i] = 0.0;
    }
  }

  let qOut, pOut, alignDiffDeg = 0.0;
  const zeroHit = wTot <= 1e-6;
  if (!zeroHit) {
    const qnNo = quatNorm([qNo0, qNo1, qNo2, qNo3]);
    const qnAl = quatNorm([qAl0, qAl1, qAl2, qAl3]);
    alignDiffDeg = quatAngleDeg(qnNo, qnAl);
    qOut = strictNoAlign ? qnNo : qnAl;
    pOut = [px / wTot, py / wTot, pz / wTot];
  } else {
    qOut = rule.restLocalQuat.slice();
    pOut = rule.restLocalPos.slice();
  }

  const liftDeg = quatAngleDeg(rule.restLocalQuat, qOut);
  return { pos: pOut, quat: qOut, negW, alignDiffDeg, liftDeg, activeWeights, wTot, zeroHit };
}

/**
 * 实时编译前审计：模拟 nekomdl AngleMatrix -> MatrixQuaternion 检查同半球与 32-trigger 上限。
 */
export function auditVrdRule(rule) {
  const triggers = rule.triggers || [];
  const compQs = triggers.map(t => simulateNekomdlQuat(t.eoDeg || quatToEulerXYZDeg(t.qo)));
  const signs = new Set(compQs.map(q => (q[0] >= 0 ? 1 : -1)));
  let minPairDot = 1.0;
  for (let i = 0; i < compQs.length; i++) {
    for (let j = i + 1; j < compQs.length; j++) {
      const d = quatDot(compQs[i], compQs[j]);
      if (d < minPairDot) minPairDot = d;
    }
  }
  const issues = [];
  let status = 'ok';
  if (triggers.length > 32) {
    issues.push(`Trigger 数量 (${triggers.length}) 超过 NekoMDL 32 上限`);
    status = 'danger';
  }
  if (signs.size > 1) {
    issues.push(`反半球翻号风险 (w符号混杂, minDot=${minPairDot.toFixed(3)})，游戏实机 NO_ALIGN 会爆裂！`);
    status = 'danger';
  } else if (minPairDot < 0.35) {
    issues.push(`Trigger 间点积偏低 (${minPairDot.toFixed(3)} < 0.35)，接近反半球边界`);
    if (status === 'ok') status = 'warn';
  }
  return {
    status,
    triggerCount: triggers.length,
    wSigns: Array.from(signs),
    minPairDot,
    issues,
  };
}

/** 同步单条 Trigger 的四元数与欧拉角（用模拟 nekomdl 的结果确保所见即编译后实机！） */
export function syncTriggerFromEulers(trigger) {
  const qt = simulateNekomdlQuat(trigger.etDeg);
  const qo = simulateNekomdlQuat(trigger.eoDeg);
  trigger.qt = qt;
  trigger.qo = qo;
  return trigger;
}

export function syncTriggerFromQuats(trigger) {
  const etDeg = quatToEulerXYZDeg(trigger.qt);
  const eoDeg = quatToEulerXYZDeg(trigger.qo);
  trigger.etDeg = etDeg.map(v => +v.toFixed(4));
  trigger.eoDeg = eoDeg.map(v => +v.toFixed(4));
  // 写回 nekomdl 实际编译态符号，保证模拟器实时看到实机真实符号！
  trigger.qt = simulateNekomdlQuat(trigger.etDeg);
  trigger.qo = simulateNekomdlQuat(trigger.eoDeg);
  return trigger;
}

/**
 * 高层调参模式 1：无损倍率缩放现有 VRD Trigger（不破坏原模型任何自定义方位与结构）
 * @param {object} origRule - 该骨加载时的原始 VRD 规则快照
 * @param {object} opts - { liftScale, tolScale, posScale, minTolDeg, maxTolDeg }
 */
export function buildScaledVrdTriggers(origRule, opts) {
  const {
    liftScale = 1.0,
    liftBiasDeg = 0.0,
    runBiasDeg = 0.0,
    crouchBiasDeg = 0.0,
    highCrouchBiasDeg = 0.0,
    tolScale = 1.0,
    posScale = 1.0,
    minTolDeg = 10.0,
    maxTolDeg = 179.0,
  } = opts;

  const qRest = origRule.restLocalQuat;
  const RRestT = mat3Transpose(quatToMat3(qRest));
  const pRest = origRule.restLocalPos;
  const qCtrl0 = origRule.ctrlRestQuat;

  // 平滑分段权重函数：根据每个原厂 Trigger 所在的大腿抬角，平滑决定受跑步/下蹲/高蹲偏置的影响
  const bandWeight = (deg, center, halfWidth) => {
    const d = Math.abs(deg - center);
    return d >= halfWidth ? 0.0 : 1.0 - d / halfWidth;
  };

  return origRule.triggers.map(t => {
    // 1. 容差缩放（179° 全局兜底零锚保持不动）
    let tolDeg = t.tolDeg;
    if (tolDeg < 170.0) {
      tolDeg = clamp(tolDeg * tolScale, minTolDeg, maxTolDeg);
    }

    // 2. 提取相对静姿的旋转轴角，按 liftScale 缩放并叠加全局与分段偏置（零锚严格保持 0° 不乱翘）
    const ROut = quatToMat3(t.qo);
    const RDelta = mat3Mul(ROut, RRestT);
    let dq = mat3ToQuat(RDelta);
    if (dq[0] < 0) dq = [-dq[0], -dq[1], -dq[2], -dq[3]];
    const angDeg = 2.0 * Math.acos(clamp(dq[0], -1.0, 1.0)) * RAD2DEG;

    let qNew;
    if (angDeg > 0.25) {
      const ctrlAng = quatAngleDeg(qCtrl0, t.qt);
      const bandBias =
        runBiasDeg * bandWeight(ctrlAng, 45.0, 28.0) +
        crouchBiasDeg * bandWeight(ctrlAng, 88.0, 32.0) +
        highCrouchBiasDeg * bandWeight(ctrlAng, 125.0, 35.0);
      const ax = vec3Norm([dq[1], dq[2], dq[3]]);
      const scaledAng = clamp(angDeg * liftScale + liftBiasDeg + bandBias, 0.0, 115.0);
      const dqScaled = axisAngleToQuat(ax, scaledAng);
      qNew = quatNorm(quatMul(dqScaled, qRest));
    } else {
      qNew = qRest.slice();
    }

    // 3. 相对静姿位移按 posScale 缩放
    const posNew = [
      pRest[0] + (t.pos[0] - pRest[0]) * posScale,
      pRest[1] + (t.pos[1] - pRest[1]) * posScale,
      pRest[2] + (t.pos[2] - pRest[2]) * posScale,
    ];

    const trig = {
      tolDeg: +tolDeg.toFixed(4),
      qt: t.qt.slice(),
      qo: qNew,
      pos: posNew,
      etDeg: t.etDeg.slice(),
      eoDeg: [0, 0, 0],
    };
    return syncTriggerFromQuats(trig);
  });
}

/**
 * 高层调参模式 2：Manuka 丝滑宽容差配方一键生成器（4~6 Trigger, 80°~100° 超宽重叠容差）
 * 严格依据《Manuka_花花蛋糕公主_裙摆VRD飘动与防陷地拆解复核.md》：
 *   T0: 站立基准 -> 0°
 *   T1: 前抬 90° -> lift90Deg
 *   T2: 前抬 90° + 外展 30° -> liftCrouchAbdDeg（分膝下蹲）
 *   T3: 外展 30°（不前抬） -> 0°（中性锚点，压住分腿/后迈误掀）
 *   T4(可选): 前抬 125° -> lift125Deg（防手枪 130° 极限蹲饱和）
 *   T5(可选): 后摆 -30° -> backLiftDeg（后片避让或前片归零防误掀）
 *
 * @param {object} rule - 目标裙摆 VRD 规则（提供 ctrlRestQuat, restLocalQuat, restLocalPos, liftAxisPelvis, side）
 * @param {number[]} pelvisStandWorldR3 - 站立时 Pelvis 世界旋转矩阵(3x3)，用于把世界前抬/外展方向精确转入 Pelvis 局部空间
 * @param {object} cfg - 配方参数
 */
export function generateManukaVrdTriggers(rule, pelvisStandWorldR3, cfg) {
  const {
    toleranceDeg = 90.0,
    lift45Deg = null,
    lift90Deg = 60.0,
    liftCrouchAbdDeg = 56.0,
    enableHighCrouch125 = false,
    lift125Deg = 76.0,
    enableNeutralAnchor = true,
    enableBackAnchor = false,
    backLiftDeg = 0.0,
    axisTiltDeg = 0.0,
    outPushInch = 0.0,
    deadzoneDeg = 0.0,
  } = cfg;

  const R = pelvisStandWorldR3;
  // R 为行主序，R^T * v 为按行组合：
  //   R^T * [-1, 0, 0] = [-R[0], -R[1], -R[2]] (前抬轴)
  //   R^T * [ 0, s, 0] = [ R[3]*s, R[4]*s, R[5]*s] (外展轴)
  //   R^T * [ 0, 0, 1] = [ R[6], R[7], R[8]] (垂直偏转轴)
  const fwdAxisPel = vec3Norm([-R[0], -R[1], -R[2]]);
  const isRight = (rule.ctrlName || '').toLowerCase().includes('_r_') || rule.side === 'R';
  const abdSign = isRight ? 1.0 : -1.0;
  const abdAxisPel = vec3Norm([R[3] * abdSign, R[4] * abdSign, R[5] * abdSign]);
  const upAxisPel = vec3Norm([R[6], R[7], R[8]]);

  // 微调外掀轴（绕 Pelvis 垂直轴偏转 axisTiltDeg）
  let liftAxis = rule.liftAxisPelvis ? rule.liftAxisPelvis.slice() : [1, 0, 0];
  if (Math.abs(axisTiltDeg) > 0.01) {
    const tiltDir = isRight ? -axisTiltDeg : axisTiltDeg;
    const qTilt = axisAngleToQuat(upAxisPel, tiltDir);
    const Rt = quatToMat3(qTilt);
    liftAxis = vec3Norm([
      Rt[0] * liftAxis[0] + Rt[1] * liftAxis[1] + Rt[2] * liftAxis[2],
      Rt[3] * liftAxis[0] + Rt[4] * liftAxis[1] + Rt[5] * liftAxis[2],
      Rt[6] * liftAxis[0] + Rt[7] * liftAxis[1] + Rt[8] * liftAxis[2],
    ]);
  }

  // 外推方向：裙摆向前(-Y)在 Pelvis 局部的方向
  const pushDirPel = vec3Norm([-R[3], -R[4], -R[5]]);

  const qCtrl0 = rule.ctrlRestQuat;
  const qRest = rule.restLocalQuat;
  const pRest = rule.restLocalPos;

  function makeCtrlPose(fwdDeg, abdDeg, twistDeg = 0.0) {
    let q = qCtrl0.slice();
    if (Math.abs(twistDeg) > 1e-4) {
      q = quatMul(axisAngleToQuat(upAxisPel, twistDeg), q);
    }
    if (Math.abs(abdDeg) > 1e-4) {
      q = quatMul(axisAngleToQuat(abdAxisPel, abdDeg), q);
    }
    if (Math.abs(fwdDeg) > 1e-4) {
      q = quatMul(axisAngleToQuat(fwdAxisPel, fwdDeg), q);
    }
    return quatNorm(q);
  }

  const hasDz = deadzoneDeg >= 4.0;
  const effLift45 = (lift45Deg !== null && lift45Deg !== undefined) ? lift45Deg : (lift90Deg * 0.5);
  const isPureManuka = !hasDz && toleranceDeg >= 78.0 && Math.abs(effLift45 - lift90Deg * 0.5) <= 4.0;
  const nodes = [];

  if (isPureManuka) {
    // 经典 Manuka 4~6T 超宽 3D 容差结构（全向 85°~95° 巨型圆锥，在蹲走 47° 外展+自转下绝不脱靶、零跳变！）
    const tol = toleranceDeg;
    nodes.push({ qt: makeCtrlPose(0, 0), tol, val: 0.0, pushFrac: 0.0 });
    nodes.push({ qt: makeCtrlPose(90, 0), tol, val: lift90Deg, pushFrac: 1.0 });
    nodes.push({ qt: makeCtrlPose(90, 30), tol, val: liftCrouchAbdDeg, pushFrac: 1.0 });
    if (enableNeutralAnchor) {
      nodes.push({ qt: makeCtrlPose(0, 30), tol, val: 0.0, pushFrac: 0.0 });
    }
    if (enableHighCrouch125) {
      const cmd125 = clamp(lift125Deg + (lift125Deg - lift90Deg) * 0.65, lift90Deg, 106.0);
      nodes.push({ qt: makeCtrlPose(125, 0), tol: Math.max(tol * 0.85, 72.0), val: cmd125, pushFrac: 1.3 });
    }
    if (enableBackAnchor) {
      nodes.push({ qt: makeCtrlPose(-30, 0), tol: Math.max(tol * 0.72, 60.0), val: backLiftDeg, pushFrac: 0.0 });
    }
    // 4 个 SO(3) 对角防脱靶护盾（(±55°外展, ±55°自转), tol=68° < 70.79° → 对 1D 轴严格 0° 零干扰，彻底兜住 8 向蹲走极端内收/扭胯！）
    for (const [sa, st] of [[1, 1], [1, -1], [-1, 1], [-1, -1]]) {
      const v = sa > 0 ? lift90Deg * 0.5 : lift90Deg * 0.35;
      nodes.push({ qt: makeCtrlPose(30, sa * 55.0, st * 55.0), tol: 68.0, val: v, pushFrac: 0.35 });
    }
  } else {
    // 严格单调 3 等分均匀帽函数网格 + SO(3) 对角防脱靶保护翼：
    //   - 主干保证 1D 曲线严格单调、0 折角、0 回落峰、死区 0 漏掀；
    //   - 在 (±55° 外展, ±55° 股骨自转) 对角象限布置 tol=68° 保护翼：到 1D 轴最小测地距离 70.79° > 68°（严格 0.0000° 零干扰），
    //     而在真实 3D 8向蹲走/跑步扭胯极端偏离下无缝接管，彻底消灭脱靶跳变！
    const dz = hasDz ? deadzoneDeg : 0.0;
    const step = (90.0 - dz) / 3.0;
    const evalPiecewise = (x) => {
      if (x <= dz) return 0.0;
      if (x <= 45.0) return effLift45 * (x - dz) / Math.max(1.0, 45.0 - dz);
      if (x <= 90.0) return effLift45 + (lift90Deg - effLift45) * (x - 45.0) / 45.0;
      if (!enableHighCrouch125) return lift90Deg;
      if (x <= 125.0) return lift90Deg + (lift125Deg - lift90Deg) * (x - 90.0) / 35.0;
      return lift125Deg;
    };
    const evalPushFrac = (x) => {
      if (x <= dz) return 0.0;
      if (x <= 90.0) return (x - dz) / Math.max(1.0, 90.0 - dz);
      return enableHighCrouch125 ? (1.0 + 0.3 * Math.min(1.0, (x - 90.0) / 35.0)) : 1.0;
    };

    const smoothMul = clamp(1.0 + Math.max(0.0, toleranceDeg - 65.0) / 140.0, 1.0, 1.35);

    if (hasDz) {
      nodes.push({ qt: makeCtrlPose(0, 0), tol: dz + 1.0, val: 0.0, pushFrac: 0.0 });
    }
    const maxK = Math.ceil((135.0 - dz) / step);
    for (let k = 0; k <= maxK; k++) {
      const x = dz + k * step;
      const rawTol = k === 0 ? step : step * smoothMul;
      const nodeTol = (hasDz && k > 0) ? Math.min(rawTol, x - dz + 0.2) : rawTol;
      const finalTol = (k === maxK) ? Math.max(step, nodeTol, 34.0) : Math.max(step, nodeTol);
      nodes.push({
        qt: makeCtrlPose(x, 0),
        tol: finalTol,
        val: clamp(evalPiecewise(x), -45.0, 108.0),
        pushFrac: evalPushFrac(x),
      });
    }
    // SO(3) 对角外展+股骨自转防脱靶护盾（共 12 个翼锚，总计 <= 21T，远低于 32T 上限）
    for (const x of [0, 60, 110]) {
      const v = clamp(evalPiecewise(x), -45.0, 105.0);
      const pf = evalPushFrac(x);
      const vAbd = x >= 60 ? clamp(liftCrouchAbdDeg * (v / Math.max(1.0, lift90Deg)), -45.0, 105.0) : v;
      for (const [sa, st] of [[1, 1], [1, -1], [-1, 1], [-1, -1]]) {
        nodes.push({ qt: makeCtrlPose(x, sa * 55.0, st * 55.0), tol: 68.0, val: sa > 0 ? vAbd : v, pushFrac: pf });
      }
    }
    if (enableBackAnchor) {
      nodes.push({ qt: makeCtrlPose(-30, 0), tol: 38.0, val: backLiftDeg, pushFrac: 0.0 });
    }
  }

  return nodes.map(nd => {
    const dq = Math.abs(nd.val) > 1e-4 ? axisAngleToQuat(liftAxis, nd.val) : [1, 0, 0, 0];
    const qo = quatNorm(quatMul(dq, qRest));
    const push = outPushInch * nd.pushFrac;
    const pos = [
      pRest[0] + pushDirPel[0] * push,
      pRest[1] + pushDirPel[1] * push,
      pRest[2] + pushDirPel[2] * push,
    ];
    return syncTriggerFromQuats({
      tolDeg: +nd.tol.toFixed(4),
      qt: nd.qt,
      qo,
      pos,
      etDeg: [0, 0, 0],
      eoDeg: [0, 0, 0],
    });
  });
}

/**
 * 捕获当前帧驱动大腿姿态，为选中裙骨新增一条 Trigger（专治精确修补某一特定穿模姿态！）
 */
export function createCapturedTrigger(rule, currentCtrlQuat, tolDeg = 48.0, liftDeg = 45.0, outPush = 0.0, pelvisStandWorldR3 = null) {
  const liftAxis = rule.liftAxisPelvis || [1, 0, 0];
  const dq = axisAngleToQuat(liftAxis, liftDeg);
  const qo = quatNorm(quatMul(dq, rule.restLocalQuat));
  const pos = rule.restLocalPos.slice();
  if (Math.abs(outPush) > 1e-4 && pelvisStandWorldR3) {
    const RpelT = mat3Transpose(pelvisStandWorldR3);
    const pushDir = vec3Norm([RpelT[1] * (-1), RpelT[4] * (-1), RpelT[7] * (-1)]);
    pos[0] += pushDir[0] * outPush;
    pos[1] += pushDir[1] * outPush;
    pos[2] += pushDir[2] * outPush;
  }
  return syncTriggerFromQuats({
    tolDeg: +tolDeg.toFixed(4),
    qt: currentCtrlQuat.slice(),
    qo,
    pos,
    etDeg: [0, 0, 0],
    eoDeg: [0, 0, 0],
  });
}
