/**
 * 1:1 Valve Source 1 JiggleBone 物理求解器
 * 逐行忠实移植自 ValveSoftware/source-sdk-2013/src/public/jigglebones.cpp
 * (CJiggleBones::BuildJiggleTransformations, Michael Booth / Turtle Rock Studios)
 *
 * 坐标系约定：原生 Source 1 世界坐标系（Z 向上，单位 inch，骨骼伸出轴为 +Z 列向量 goalForward）
 */
import { DEG2RAD, RAD2DEG, clamp } from './math_source.js';

export const JIGGLE_IS_FLEXIBLE           = 0x01;
export const JIGGLE_IS_RIGID              = 0x02;
export const JIGGLE_HAS_YAW_CONSTRAINT    = 0x04;
export const JIGGLE_HAS_PITCH_CONSTRAINT  = 0x08;
export const JIGGLE_HAS_ANGLE_CONSTRAINT  = 0x10;
export const JIGGLE_HAS_LENGTH_CONSTRAINT = 0x20;
export const JIGGLE_HAS_BASE_SPRING       = 0x40;
export const JIGGLE_IS_BOING              = 0x80;

export class JiggleSolver {
  constructor() {
    /** @type {Map<number, object>} boneIndex -> JiggleData */
    this.states = new Map();
    this.currentTime = 0.0;
    this.framerateCutoff = 20.0; // cl_jiggle_bone_framerate_cutoff 默认 20 FPS
    this.maxDeflectionDeg = 0.0;
    this.blowupCount = 0;
  }

  reset() {
    this.states.clear();
    this.currentTime = 0.0;
    this.maxDeflectionDeg = 0.0;
    this.blowupCount = 0;
  }

  _initData(boneIndex, currentTime, basePos, tipPos, goalLeft) {
    return {
      bone: boneIndex,
      lastUpdate: currentTime,
      basePos: [basePos[0], basePos[1], basePos[2]],
      baseLastPos: [basePos[0], basePos[1], basePos[2]],
      baseVel: [0, 0, 0],
      baseAccel: [0, 0, 0],
      tipPos: [tipPos[0], tipPos[1], tipPos[2]],
      tipVel: [0, 0, 0],
      tipAccel: [0, 0, 0],
      lastLeft: [goalLeft[0], goalLeft[1], goalLeft[2]],
      lastBoingPos: [basePos[0], basePos[1], basePos[2]],
      boingDir: [0, 0, 1],
      boingVelDir: [0, 0, 1],
      boingSpeed: 0.0,
      boingTime: 0.0,
      curDeflectionDeg: 0.0,
    };
  }

  /**
   * 推进一个仿真步长
   * @param {number} dt - 步长（秒）
   */
  beginStep(dt) {
    this.currentTime += dt;
    this.maxDeflectionDeg = 0.0;
  }

  /**
   * 1:1 BuildJiggleTransformations
   * @param {number} boneIndex
   * @param {object} info - mstudiojigglebone_t 参数对象
   * @param {Float64Array} goalMX - 4x4 列主序世界空间目标矩阵
   * @param {Float64Array} outMX - 4x4 列主序输出世界空间矩阵
   * @param {number[]} [windAccel] - 可选的测试微风加速度 [ax, ay, az]（默认 [0,0,0] 严格实机）
   */
  solveBone(boneIndex, info, goalMX, outMX, windAccel = null) {
    const gbx = goalMX[12], gby = goalMX[13], gbz = goalMX[14];
    const glx = goalMX[0],  gly = goalMX[1],  glz = goalMX[2];  // col 0: goalLeft (+X)
    const gux = goalMX[4],  guy = goalMX[5],  guz = goalMX[6];  // col 1: goalUp   (+Y)
    const gfx = goalMX[8],  gfy = goalMX[9],  gfz = goalMX[10]; // col 2: goalForward (+Z)

    const length = Math.max(0.01, info.length);
    const gtx = gbx + length * gfx;
    const gty = gby + length * gfy;
    const gtz = gbz + length * gfz;

    let data = this.states.get(boneIndex);
    if (!data) {
      data = this._initData(boneIndex, this.currentTime, [gbx, gby, gbz], [gtx, gty, gtz], [glx, gly, glz]);
      this.states.set(boneIndex, data);
      outMX.set(goalMX);
      return;
    }

    const timeTolerance = 0.5;
    if (this.currentTime - data.lastUpdate > timeTolerance || this.currentTime < data.lastUpdate) {
      data = this._initData(boneIndex, this.currentTime, [gbx, gby, gbz], [gtx, gty, gtz], [glx, gly, glz]);
      this.states.set(boneIndex, data);
    }

    let deltaT = this.currentTime - data.lastUpdate;
    if (deltaT < 0.001) {
      deltaT = 0.001;
    } else if (this.framerateCutoff > 0 && deltaT > 1.0 / this.framerateCutoff) {
      // 超出低帧率保护阈值时，同 Source 引擎回退到 goalMX 并重置时间戳
      data.lastUpdate = this.currentTime;
      outMX.set(goalMX);
      return;
    }
    data.lastUpdate = this.currentTime;

    const flags = info.flags | 0;
    outMX.set(goalMX);

    // -------------------------------------------------------------------
    // 1. Bone tip flex (IS_FLEXIBLE | IS_RIGID)
    // -------------------------------------------------------------------
    if (flags & (JIGGLE_IS_FLEXIBLE | JIGGLE_IS_RIGID)) {
      // Valve 源码 L148: 重力直接按 -tipMass 施加在世界 Z 轴！
      data.tipAccel[2] -= info.tipMass;

      // 可选测试微风（默认为 0，严格实机）
      if (windAccel) {
        data.tipAccel[0] += windAccel[0];
        data.tipAccel[1] += windAccel[1];
        data.tipAccel[2] += windAccel[2];
      }

      if (flags & JIGGLE_IS_FLEXIBLE) {
        const ex = gtx - data.tipPos[0];
        const ey = gty - data.tipPos[1];
        const ez = gtz - data.tipPos[2];

        const locEx = glx * ex + gly * ey + glz * ez;
        const locEy = gux * ex + guy * ey + guz * ez;
        const locEz = gfx * ex + gfy * ey + gfz * ez;

        const locVx = glx * data.tipVel[0] + gly * data.tipVel[1] + glz * data.tipVel[2];
        const locVy = gux * data.tipVel[0] + guy * data.tipVel[1] + guz * data.tipVel[2];

        const yawAccel = info.yawStiffness * locEx - info.yawDamping * locVx;
        const pitchAccel = info.pitchStiffness * locEy - info.pitchDamping * locVy;

        if (flags & JIGGLE_HAS_LENGTH_CONSTRAINT) {
          data.tipAccel[0] += yawAccel * glx + pitchAccel * gux;
          data.tipAccel[1] += yawAccel * gly + pitchAccel * guy;
          data.tipAccel[2] += yawAccel * glz + pitchAccel * guz;
        } else {
          const locVz = gfx * data.tipVel[0] + gfy * data.tipVel[1] + gfz * data.tipVel[2];
          const alongAccel = info.alongStiffness * locEz - info.alongDamping * locVz;
          data.tipAccel[0] += yawAccel * glx + pitchAccel * gux + alongAccel * gfx;
          data.tipAccel[1] += yawAccel * gly + pitchAccel * guy + alongAccel * gfy;
          data.tipAccel[2] += yawAccel * glz + pitchAccel * guz + alongAccel * gfz;
        }
      }

      // 显式欧拉积分（Valve 源码 L190-194）
      data.tipVel[0] += data.tipAccel[0] * deltaT;
      data.tipVel[1] += data.tipAccel[1] * deltaT;
      data.tipVel[2] += data.tipAccel[2] * deltaT;

      data.tipPos[0] += data.tipVel[0] * deltaT;
      data.tipPos[1] += data.tipVel[1] * deltaT;
      data.tipPos[2] += data.tipVel[2] * deltaT;

      data.tipAccel[0] = 0; data.tipAccel[1] = 0; data.tipAccel[2] = 0;

      // 数值防爆监控（如用户调了极端 stiffness=9999 + damping=0 导致欧拉发散）
      if (!Number.isFinite(data.tipPos[0]) || !Number.isFinite(data.tipPos[1]) || !Number.isFinite(data.tipPos[2]) ||
          Math.abs(data.tipPos[0] - gtx) > 1e4 || Math.abs(data.tipPos[1] - gty) > 1e4 || Math.abs(data.tipPos[2] - gtz) > 1e4) {
        this.blowupCount++;
        data.tipPos[0] = gtx; data.tipPos[1] = gty; data.tipPos[2] = gtz;
        data.tipVel[0] = 0;   data.tipVel[1] = 0;   data.tipVel[2] = 0;
      }

      // Yaw / Pitch 平面约束（Valve 源码 L199-397）
      if (flags & (JIGGLE_HAS_YAW_CONSTRAINT | JIGGLE_HAS_PITCH_CONSTRAINT)) {
        let ax = data.tipPos[0] - gbx;
        let ay = data.tipPos[1] - gby;
        let az = data.tipPos[2] - gbz;

        let locAx = glx * ax + gly * ay + glz * az;
        let locAy = gux * ax + guy * ay + guz * az;
        let locAz = gfx * ax + gfy * ay + gfz * az;

        if (flags & JIGGLE_HAS_YAW_CONSTRAINT) {
          const minYaw = info.minYaw !== undefined ? info.minYaw : (info.minYawDeg || 0) * DEG2RAD;
          const maxYaw = info.maxYaw !== undefined ? info.maxYaw : (info.maxYawDeg || 0) * DEG2RAD;
          const yawErr = Math.atan2(locAx, locAz);
          let atLimit = false, yaw = 0;
          if (yawErr < minYaw) { atLimit = true; yaw = minYaw; }
          else if (yawErr > maxYaw) { atLimit = true; yaw = maxYaw; }
          if (atLimit) {
            const sy = Math.sin(yaw), cy = Math.cos(yaw);
            // limitMatrix = goalMX * yawMatrix
            const llx = glx * cy - gfx * sy, lly = gly * cy - gfy * sy, llz = glz * cy - gfz * sy;
            const lux = gux, luy = guy, luz = guz;
            const lfx = glx * sy + gfx * cy, lfy = gly * sy + gfy * cy, lfz = glz * sy + gfz * cy;
            const limAy = lux * ax + luy * ay + luz * az;
            const limAz = lfx * ax + lfy * ay + lfz * az;
            data.tipPos[0] = gbx + limAy * lux + limAz * lfx;
            data.tipPos[1] = gby + limAy * luy + limAz * lfy;
            data.tipPos[2] = gbz + limAy * luz + limAz * lfz;
            data.tipVel[0] = 0; data.tipVel[1] = 0; data.tipVel[2] = 0;
            // 更新 along 供紧随其后的 pitch 约束使用
            ax = data.tipPos[0] - gbx; ay = data.tipPos[1] - gby; az = data.tipPos[2] - gbz;
            locAx = glx * ax + gly * ay + glz * az;
            locAy = gux * ax + guy * ay + guz * az;
            locAz = gfx * ax + gfy * ay + gfz * az;
          }
        }

        if (flags & JIGGLE_HAS_PITCH_CONSTRAINT) {
          const minPitch = info.minPitch !== undefined ? info.minPitch : (info.minPitchDeg || 0) * DEG2RAD;
          const maxPitch = info.maxPitch !== undefined ? info.maxPitch : (info.maxPitchDeg || 0) * DEG2RAD;
          const pitchErr = Math.atan2(locAy, locAz);
          let atLimit = false, pitch = 0;
          if (pitchErr < minPitch) { atLimit = true; pitch = minPitch; }
          else if (pitchErr > maxPitch) { atLimit = true; pitch = maxPitch; }
          if (atLimit) {
            const sp = Math.sin(pitch), cp = Math.cos(pitch);
            const llx = glx, lly = gly, llz = glz;
            const lfx = gux * sp + gfx * cp, lfy = guy * sp + gfy * cp, lfz = guz * sp + gfz * cp;
            const limAx = llx * ax + lly * ay + llz * az;
            const limAz = lfx * ax + lfy * ay + lfz * az;
            data.tipPos[0] = gbx + limAx * llx + limAz * lfx;
            data.tipPos[1] = gby + limAx * lly + limAz * lfy;
            data.tipPos[2] = gbz + limAx * llz + limAz * lfz;
            data.tipVel[0] = 0; data.tipVel[1] = 0; data.tipVel[2] = 0;
          }
        }
      }

      // 归一化当前 forward = normalize(tipPos - goalBasePosition)
      let fx = data.tipPos[0] - gbx;
      let fy = data.tipPos[1] - gby;
      let fz = data.tipPos[2] - gbz;
      let flen = Math.hypot(fx, fy, fz);
      if (flen > 1e-8) {
        fx /= flen; fy /= flen; fz /= flen;
      } else {
        fx = gfx; fy = gfy; fz = gfz;
      }

      // Angle constraint（Valve 源码 L403-426）
      if (flags & JIGGLE_HAS_ANGLE_CONSTRAINT) {
        const angleLimit = info.angleLimitDeg !== undefined ? info.angleLimitDeg * DEG2RAD : info.angleLimit;
        const dot = clamp(fx * gfx + fy * gfy + fz * gfz, -1.0, 1.0);
        let angleBetween = Math.acos(dot);
        if (dot < 0.0) {
          angleBetween = 2.0 * Math.PI - angleBetween;
        }
        if (angleBetween > angleLimit) {
          const maxBetween = length * Math.sin(angleLimit);
          let dx = gtx - data.tipPos[0];
          let dy = gty - data.tipPos[1];
          let dz = gtz - data.tipPos[2];
          const dlen = Math.hypot(dx, dy, dz);
          if (dlen > 1e-8) {
            dx /= dlen; dy /= dlen; dz /= dlen;
            data.tipPos[0] = gtx - maxBetween * dx;
            data.tipPos[1] = gty - maxBetween * dy;
            data.tipPos[2] = gtz - maxBetween * dz;
            fx = data.tipPos[0] - gbx;
            fy = data.tipPos[1] - gby;
            fz = data.tipPos[2] - gbz;
            flen = Math.hypot(fx, fy, fz);
            if (flen > 1e-8) { fx /= flen; fy /= flen; fz /= flen; }
            else { fx = gfx; fy = gfy; fz = gfz; }
          }
        }
      }

      // Length constraint（Valve 源码 L428-435）
      if (flags & JIGGLE_HAS_LENGTH_CONSTRAINT) {
        data.tipPos[0] = gbx + length * fx;
        data.tipPos[1] = gby + length * fy;
        data.tipPos[2] = gbz + length * fz;

        const vDotF = data.tipVel[0] * fx + data.tipVel[1] * fy + data.tipVel[2] * fz;
        data.tipVel[0] -= vDotF * fx;
        data.tipVel[1] -= vDotF * fy;
        data.tipVel[2] -= vDotF * fz;
      }

      // 记录当前实时偏转角供 UI 监控
      const finalDot = clamp(fx * gfx + fy * gfy + fz * gfz, -1.0, 1.0);
      const defl = Math.acos(finalDot) * RAD2DEG;
      data.curDeflectionDeg = defl;
      if (defl > this.maxDeflectionDeg) this.maxDeflectionDeg = defl;

      // 重建正交基底矩阵（Valve 源码 L448-477）
      // left = normalize(cross(goalUp, forward)); up = cross(forward, left)
      let lx = guy * fz - guz * fy;
      let ly = guz * fx - gux * fz;
      let lz = gux * fy - guy * fx;
      const llen = Math.hypot(lx, ly, lz);
      if (llen > 1e-6) {
        lx /= llen; ly /= llen; lz /= llen;
        data.lastLeft[0] = lx; data.lastLeft[1] = ly; data.lastLeft[2] = lz;
      } else {
        lx = data.lastLeft[0]; ly = data.lastLeft[1]; lz = data.lastLeft[2];
      }
      const ux = fy * lz - fz * ly;
      const uy = fz * lx - fx * lz;
      const uz = fx * ly - fy * lx;

      outMX[0] = lx; outMX[1] = ly; outMX[2] = lz; outMX[3] = 0;
      outMX[4] = ux; outMX[5] = uy; outMX[6] = uz; outMX[7] = 0;
      outMX[8] = fx; outMX[9] = fy; outMX[10] = fz; outMX[11] = 0;
      outMX[12] = gbx; outMX[13] = gby; outMX[14] = gbz; outMX[15] = 1;
    }

    // -------------------------------------------------------------------
    // 2. Bone base spring (JIGGLE_HAS_BASE_SPRING)
    // -------------------------------------------------------------------
    if (flags & JIGGLE_HAS_BASE_SPRING) {
      data.baseAccel[2] -= (info.baseMass || 0);
      const ex = gbx - data.basePos[0];
      const ey = gby - data.basePos[1];
      const ez = gbz - data.basePos[2];
      const bk = info.baseStiffness || 0;
      const bc = info.baseDamping || 0;
      data.baseAccel[0] += bk * ex - bc * data.baseVel[0];
      data.baseAccel[1] += bk * ey - bc * data.baseVel[1];
      data.baseAccel[2] += bk * ez - bc * data.baseVel[2];

      data.baseVel[0] += data.baseAccel[0] * deltaT;
      data.baseVel[1] += data.baseAccel[1] * deltaT;
      data.baseVel[2] += data.baseAccel[2] * deltaT;
      data.basePos[0] += data.baseVel[0] * deltaT;
      data.basePos[1] += data.baseVel[1] * deltaT;
      data.basePos[2] += data.baseVel[2] * deltaT;
      data.baseAccel[0] = 0; data.baseAccel[1] = 0; data.baseAccel[2] = 0;

      const ox = data.basePos[0] - gbx;
      const oy = data.basePos[1] - gby;
      const oz = data.basePos[2] - gbz;
      let locX = clamp(glx * ox + gly * oy + glz * oz, info.baseMinLeft || 0, info.baseMaxLeft || 0);
      let locY = clamp(gux * ox + guy * oy + guz * oz, info.baseMinUp || 0, info.baseMaxUp || 0);
      let locZ = clamp(gfx * ox + gfy * oy + gfz * oz, info.baseMinForward || 0, info.baseMaxForward || 0);

      data.basePos[0] = gbx + locX * glx + locY * gux + locZ * gfx;
      data.basePos[1] = gby + locX * gly + locY * guy + locZ * gfy;
      data.basePos[2] = gbz + locX * glz + locY * guz + locZ * gfz;

      data.baseVel[0] = (data.basePos[0] - data.baseLastPos[0]) / deltaT;
      data.baseVel[1] = (data.basePos[1] - data.baseLastPos[1]) / deltaT;
      data.baseVel[2] = (data.basePos[2] - data.baseLastPos[2]) / deltaT;
      data.baseLastPos[0] = data.basePos[0];
      data.baseLastPos[1] = data.basePos[1];
      data.baseLastPos[2] = data.basePos[2];

      outMX[12] = data.basePos[0];
      outMX[13] = data.basePos[1];
      outMX[14] = data.basePos[2];
    }
  }
}
