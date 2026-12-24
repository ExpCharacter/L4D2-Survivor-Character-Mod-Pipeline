/**
 * 1:1 Valve Source 1 数学库（纯 Float64，四元数统一约定 [w, x, y, z]）
 * 与 tools/foot_ik_kit.py 逐公式对齐。
 */

export const DEG2RAD = Math.PI / 180.0;
export const RAD2DEG = 180.0 / Math.PI;

export function clamp(v, lo, hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}

export function vec3Len(v) {
  return Math.hypot(v[0], v[1], v[2]);
}

export function vec3Norm(v) {
  const n = Math.hypot(v[0], v[1], v[2]);
  return n > 1e-12 ? [v[0] / n, v[1] / n, v[2] / n] : [0, 0, 0];
}

export function vec3Dot(a, b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

export function vec3Cross(a, b) {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

export function quatNorm(q) {
  const n = Math.hypot(q[0], q[1], q[2], q[3]);
  if (n < 1e-12) return [1, 0, 0, 0];
  return [q[0] / n, q[1] / n, q[2] / n, q[3] / n];
}

export function quatDot(a, b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
}

export function quatConj(q) {
  return [q[0], -q[1], -q[2], -q[3]];
}

export function quatMul(a, b) {
  const [w1, x1, y1, z1] = a;
  const [w2, x2, y2, z2] = b;
  return [
    w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
    w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
    w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
  ];
}

export function quatAngleDeg(q1, q2) {
  const d = Math.min(1.0, Math.abs(quatDot(q1, q2)));
  return 2.0 * Math.acos(d) * RAD2DEG;
}

export function quatSlerp(a, b, t) {
  let dot = quatDot(a, b);
  let b0 = b[0], b1 = b[1], b2 = b[2], b3 = b[3];
  if (dot < 0.0) {
    dot = -dot;
    b0 = -b0; b1 = -b1; b2 = -b2; b3 = -b3;
  }
  if (dot > 0.9995) {
    return quatNorm([
      a[0] + t * (b0 - a[0]),
      a[1] + t * (b1 - a[1]),
      a[2] + t * (b2 - a[2]),
      a[3] + t * (b3 - a[3]),
    ]);
  }
  const theta0 = Math.acos(clamp(dot, -1.0, 1.0));
  const sin0 = Math.sin(theta0);
  const s0 = Math.sin((1.0 - t) * theta0) / sin0;
  const s1 = Math.sin(t * theta0) / sin0;
  return quatNorm([
    s0 * a[0] + s1 * b0,
    s0 * a[1] + s1 * b1,
    s0 * a[2] + s1 * b2,
    s0 * a[3] + s1 * b3,
  ]);
}

export function axisAngleToQuat(axis, deg) {
  const a = vec3Norm(axis);
  const half = (deg * DEG2RAD) * 0.5;
  const s = Math.sin(half);
  return [Math.cos(half), a[0] * s, a[1] * s, a[2] * s];
}

/** 3x3 旋转矩阵按行主序平铺为长度 9 的数组 [r00,r01,r02, r10,r11,r12, r20,r21,r22] */
export function quatToMat3(q) {
  const [w, x, y, z] = q;
  return [
    1 - 2 * (y * y + z * z), 2 * (x * y - z * w),     2 * (x * z + y * w),
    2 * (x * y + z * w),     1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
    2 * (x * z - y * w),     2 * (y * z + x * w),     1 - 2 * (x * x + y * y),
  ];
}

/** Rz @ Ry @ Rx，严格对齐 remilia_foot_ik_kit.euler_xyz_rad_to_mat3 */
export function eulerXYZRadToMat3(rx, ry, rz) {
  const cx = Math.cos(rx), sx = Math.sin(rx);
  const cy = Math.cos(ry), sy = Math.sin(ry);
  const cz = Math.cos(rz), sz = Math.sin(rz);
  return [
    cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx,
    sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx,
    -sy,     cy * sx,                cy * cx,
  ];
}

export function eulerXYZDegToMat3(rxDeg, ryDeg, rzDeg) {
  return eulerXYZRadToMat3(rxDeg * DEG2RAD, ryDeg * DEG2RAD, rzDeg * DEG2RAD);
}

/** 严格模拟 Valve MatrixQuaternion(R)（含精确分支符号！用于检测 nekomdl 反半球翻号） */
export function mat3ToQuat(R) {
  const r00 = R[0], r01 = R[1], r02 = R[2];
  const r10 = R[3], r11 = R[4], r12 = R[5];
  const r20 = R[6], r21 = R[7], r22 = R[8];
  const tr = r00 + r11 + r22;
  let q;
  if (tr > 0.0) {
    const s = Math.sqrt(tr + 1.0) * 2.0;
    q = [0.25 * s, (r21 - r12) / s, (r02 - r20) / s, (r10 - r01) / s];
  } else if (r00 > r11 && r00 > r22) {
    const s = Math.sqrt(1.0 + r00 - r11 - r22) * 2.0;
    q = [(r21 - r12) / s, 0.25 * s, (r01 + r10) / s, (r02 + r20) / s];
  } else if (r11 > r22) {
    const s = Math.sqrt(1.0 + r11 - r00 - r22) * 2.0;
    q = [(r02 - r20) / s, (r01 + r10) / s, 0.25 * s, (r12 + r21) / s];
  } else {
    const s = Math.sqrt(1.0 + r22 - r00 - r11) * 2.0;
    q = [(r10 - r01) / s, (r02 + r20) / s, (r12 + r21) / s, 0.25 * s];
  }
  return quatNorm(q);
}

export function quatToEulerXYZDeg(q) {
  const R = quatToMat3(q);
  const xy = Math.hypot(R[0], R[3]);
  let rx, ry, rz;
  if (xy > 1e-6) {
    rz = Math.atan2(R[3], R[0]);
    ry = Math.atan2(-R[6], xy);
    rx = Math.atan2(R[7], R[8]);
  } else {
    rz = Math.atan2(-R[1], R[4]);
    ry = Math.atan2(-R[6], xy);
    rx = 0.0;
  }
  return [rx * RAD2DEG, ry * RAD2DEG, rz * RAD2DEG];
}

/** 模拟 nekomdl AngleMatrix(eoDeg) -> MatrixQuaternion(R)（保留实际编译符号！） */
export function simulateNekomdlQuat(eoDeg) {
  return mat3ToQuat(eulerXYZDegToMat3(eoDeg[0], eoDeg[1], eoDeg[2]));
}

export function mat3Mul(A, B) {
  return [
    A[0]*B[0] + A[1]*B[3] + A[2]*B[6], A[0]*B[1] + A[1]*B[4] + A[2]*B[7], A[0]*B[2] + A[1]*B[5] + A[2]*B[8],
    A[3]*B[0] + A[4]*B[3] + A[5]*B[6], A[3]*B[1] + A[4]*B[4] + A[5]*B[7], A[3]*B[2] + A[4]*B[5] + A[5]*B[8],
    A[6]*B[0] + A[7]*B[3] + A[8]*B[6], A[6]*B[1] + A[7]*B[4] + A[8]*B[7], A[6]*B[2] + A[7]*B[5] + A[8]*B[8],
  ];
}

export function mat3Transpose(R) {
  return [
    R[0], R[3], R[6],
    R[1], R[4], R[7],
    R[2], R[5], R[8],
  ];
}

export function mat3MulVec(R, v) {
  return [
    R[0]*v[0] + R[1]*v[1] + R[2]*v[2],
    R[3]*v[0] + R[4]*v[1] + R[5]*v[2],
    R[6]*v[0] + R[7]*v[1] + R[8]*v[2],
  ];
}

/**
 * 4x4 仿射矩阵（列主序 Float64Array(16)，与 Three.js Matrix4 / WebGL 完全一致！）
 * 内存排布：
 *   col0 (Left/+X):  m[0],  m[1],  m[2],  0
 *   col1 (Up/+Y):    m[4],  m[5],  m[6],  0
 *   col2 (Fwd/+Z):   m[8],  m[9],  m[10], 0
 *   col3 (Pos):      m[12], m[13], m[14], 1
 */
export function mat4Identity(out = new Float64Array(16)) {
  out.fill(0);
  out[0] = out[5] = out[10] = out[15] = 1.0;
  return out;
}

export function mat4FromPosQuat(pos, q, out = new Float64Array(16)) {
  const [w, x, y, z] = q;
  const xx = x * x, yy = y * y, zz = z * z;
  const xy = x * y, xz = x * z, yz = y * z;
  const wx = w * x, wy = w * y, wz = w * z;

  out[0]  = 1 - 2 * (yy + zz);
  out[1]  = 2 * (xy + wz);
  out[2]  = 2 * (xz - wy);
  out[3]  = 0;

  out[4]  = 2 * (xy - wz);
  out[5]  = 1 - 2 * (xx + zz);
  out[6]  = 2 * (yz + wx);
  out[7]  = 0;

  out[8]  = 2 * (xz + wy);
  out[9]  = 2 * (yz - wx);
  out[10] = 1 - 2 * (xx + yy);
  out[11] = 0;

  out[12] = pos[0];
  out[13] = pos[1];
  out[14] = pos[2];
  out[15] = 1;
  return out;
}

export function mat4Mul(A, B, out = new Float64Array(16)) {
  const a00 = A[0], a01 = A[4], a02 = A[8],  a03 = A[12];
  const a10 = A[1], a11 = A[5], a12 = A[9],  a13 = A[13];
  const a20 = A[2], a21 = A[6], a22 = A[10], a23 = A[14];
  const a30 = A[3], a31 = A[7], a32 = A[11], a33 = A[15];

  for (let c = 0; c < 4; c++) {
    const o = c * 4;
    const b0 = B[o], b1 = B[o + 1], b2 = B[o + 2], b3 = B[o + 3];
    out[o]     = a00 * b0 + a01 * b1 + a02 * b2 + a03 * b3;
    out[o + 1] = a10 * b0 + a11 * b1 + a12 * b2 + a13 * b3;
    out[o + 2] = a20 * b0 + a21 * b1 + a22 * b2 + a23 * b3;
    out[o + 3] = a30 * b0 + a31 * b1 + a32 * b2 + a33 * b3;
  }
  return out;
}

/** 刚体（正交旋转 + 平移）4x4 快速求逆 */
export function mat4InvertRigid(M, out = new Float64Array(16)) {
  const r00 = M[0], r10 = M[1], r20 = M[2];
  const r01 = M[4], r11 = M[5], r21 = M[6];
  const r02 = M[8], r12 = M[9], r22 = M[10];
  const tx = M[12], ty = M[13], tz = M[14];

  out[0] = r00; out[1] = r01; out[2] = r02; out[3] = 0;
  out[4] = r10; out[5] = r11; out[6] = r12; out[7] = 0;
  out[8] = r20; out[9] = r21; out[10] = r22; out[11] = 0;
  out[12] = -(r00 * tx + r10 * ty + r20 * tz);
  out[13] = -(r01 * tx + r11 * ty + r21 * tz);
  out[14] = -(r02 * tx + r12 * ty + r22 * tz);
  out[15] = 1;
  return out;
}

export function mat4FromZRotPos(yawRad, pos, out = new Float64Array(16)) {
  const c = Math.cos(yawRad), s = Math.sin(yawRad);
  out.fill(0);
  out[0] = c;  out[4] = -s; out[8] = 0;  out[12] = pos[0];
  out[1] = s;  out[5] = c;  out[9] = 0;  out[13] = pos[1];
  out[2] = 0;  out[6] = 0;  out[10] = 1; out[14] = pos[2];
  out[3] = 0;  out[7] = 0;  out[11] = 0; out[15] = 1;
  return out;
}
