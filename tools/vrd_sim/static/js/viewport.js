/**
 * Three.js 3D 实时视口（GPU SkinnedMesh 蒙皮 + 多材质透视模式 + 骨架/限角锥 + 跑步机动态地面）
 *
 * 坐标约定：
 *   - worldRoot 绕 X 轴旋转 -90°，其内部完全保持 Source 1 原生 Z-up 坐标系（+Z 上, -Y 正面, +X 左）
 *   - 所有骨骼矩阵、蒙皮矩阵、辅助线均直接在 Source Z-up 坐标下计算，误差零引入！
 */
import * as THREE from 'three';
import { OrbitControls } from '../vendor/OrbitControls.js';

const ROLE_COLORS = {
  skin:      0xff8da1, // 亮肉粉（高对比防穿模）
  skirt:     0xe8f3ff, // 冰白
  shoe:      0x2f3b54, // 深蓝灰
  hair:      0x9aa8cf, // 淡紫灰
  face:      0xffd6c9, // 柔和肤色
  other:     0x7f8fa6, // 中性灰蓝
};

export class SimViewport {
  /**
   * @param {HTMLElement} container
   * @param {{ onBonePick?: (boneIndex: number) => void }} callbacks
   */
  constructor(container, callbacks = {}) {
    this.container = container;
    this.callbacks = callbacks;

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x11151d);

    const w = Math.max(1, container.clientWidth);
    const h = Math.max(1, container.clientHeight);
    this.camera = new THREE.PerspectiveCamera(36, w / h, 0.5, 2000);
    this.camera.position.set(40, 42, 104);

    this.renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setSize(w, h);
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.06;
    container.appendChild(this.renderer.domElement);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.target.set(0, 34, 0);
    this.controls.minDistance = 12;
    this.controls.maxDistance = 280;
    this.controls.update();

    // 柔和三点工作室布光（避免暗部糊成一团，清晰凸显裙面褶皱与穿模边界）
    const hemi = new THREE.HemisphereLight(0xf2f7ff, 0x2c3448, 1.35);
    this.scene.add(hemi);

    const keyLight = new THREE.DirectionalLight(0xfffaf2, 1.55);
    keyLight.position.set(45, 95, 75);
    this.scene.add(keyLight);

    const fillLight = new THREE.DirectionalLight(0xb9d6ff, 0.65);
    fillLight.position.set(-60, 50, 45);
    this.scene.add(fillLight);

    const rimLight = new THREE.DirectionalLight(0xd9ccff, 0.8);
    rimLight.position.set(0, 65, -80);
    this.scene.add(rimLight);

    // 无限感滚动棋盘格地面（位于 Y = 0，对应 Source Z = 0）
    this.groundGroup = new THREE.Group();
    this._buildGround();
    this.scene.add(this.groundGroup);

    // Source 1 Z-up 根节点：rotX(-90°) 将 Source (x, y, z) -> Three (x, z, -y)
    // 这样角色正面(-Y) 朝向 Three +Z（正好正对相机），头顶(+Z) 朝向 Three +Y！
    this.worldRoot = new THREE.Group();
    this.worldRoot.rotation.x = -Math.PI / 2;
    this.scene.add(this.worldRoot);

    // 角色模型载体（用于实体旋转/晃动视觉表现，默认原地居中）
    this.actorGroup = new THREE.Group();
    this.worldRoot.add(this.actorGroup);

    // 骨骼与限角锥可视化容器
    this.overlayGroup = new THREE.Group();
    this.actorGroup.add(this.overlayGroup);

    this.skinnedMesh = null;
    this.skeleton = null;
    this.boneMatrices = null;
    this.materialEntries = []; // [{ group, contrastMat, xrayMat, texturedMat, texXrayMat, texLoaded }]
    this.viewMode = 'textured';
    this.skirtOpacity = 0.45;
    this.showSkeleton = false;
    this.showCones = true;
    this.wireframe = false;

    // 辅助可视化对象
    this.skelLines = null;
    this.skelLinePos = null;
    this.skelLineCol = null;
    this.boneMarkers = []; // 可点击的 VRD/Jiggle 骨节点球
    this.coneGroup = new THREE.Group();
    this.overlayGroup.add(this.coneGroup);
    this.conePool = new Map(); // boneIndex -> { group, coneMesh, goalLine, curLine }

    // 射线点击选骨
    this.raycaster = new THREE.Raycaster();
    this.pointer = new THREE.Vector2();
    this._downPos = null;
    this.renderer.domElement.addEventListener('pointerdown', (e) => {
      this._downPos = [e.clientX, e.clientY];
    });
    this.renderer.domElement.addEventListener('pointerup', (e) => {
      if (!this._downPos) return;
      const dist = Math.hypot(e.clientX - this._downPos[0], e.clientY - this._downPos[1]);
      this._downPos = null;
      if (dist < 5 && this.showSkeleton && this.boneMarkers.length > 0) {
        this._pickBone(e);
      }
    });

    // ResizeObserver 自适应画布大小
    this._ro = new ResizeObserver(() => this.resize());
    this._ro.observe(container);
  }

  _buildGround() {
    // 制作高清晰棋盘格纹理，方便感知移动速度与脚底贴地 Z=0
    const size = 256;
    const canvas = document.createElement('canvas');
    canvas.width = size;
    canvas.height = size;
    const ctx = canvas.getContext('2d');
    ctx.fillStyle = '#181e2a';
    ctx.fillRect(0, 0, size, size);
    ctx.fillStyle = '#202838';
    ctx.fillRect(0, 0, size / 2, size / 2);
    ctx.fillRect(size / 2, size / 2, size / 2, size / 2);
    ctx.strokeStyle = 'rgba(110, 155, 220, 0.18)';
    ctx.lineWidth = 2;
    ctx.strokeRect(0, 0, size, size);

    const tex = new THREE.CanvasTexture(canvas);
    tex.wrapS = THREE.RepeatWrapping;
    tex.wrapT = THREE.RepeatWrapping;
    tex.repeat.set(24, 24);
    tex.anisotropy = 8;
    tex.colorSpace = THREE.SRGBColorSpace;
    this.groundTex = tex;

    const plane = new THREE.Mesh(
      new THREE.PlaneGeometry(576, 576),
      new THREE.MeshStandardMaterial({
        map: tex,
        roughness: 0.92,
        metalness: 0.04,
      })
    );
    plane.rotation.x = -Math.PI / 2;
    plane.position.y = -0.02;
    this.groundGroup.add(plane);

    // 脚下中心十字准星与方向箭头（提示正面朝向）
    const ring = new THREE.Mesh(
      new THREE.RingGeometry(15.5, 16.3, 48),
      new THREE.MeshBasicMaterial({ color: 0x3b82f6, transparent: true, opacity: 0.45, side: THREE.DoubleSide })
    );
    ring.rotation.x = -Math.PI / 2;
    ring.position.y = 0.01;
    this.groundGroup.add(ring);

    // 正前方指示三角形（+Z Three.js = -Y Source）
    const arrowShape = new THREE.Shape();
    arrowShape.moveTo(0, 21);
    arrowShape.lineTo(-3.2, 16.5);
    arrowShape.lineTo(3.2, 16.5);
    arrowShape.closePath();
    const arrow = new THREE.Mesh(
      new THREE.ShapeGeometry(arrowShape),
      new THREE.MeshBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.75, side: THREE.DoubleSide })
    );
    arrow.rotation.x = Math.PI / 2;
    arrow.position.y = 0.02;
    this.groundGroup.add(arrow);
  }

  /** 根据实体世界位移滚动棋盘地面，营造真实跑步机体感（每 24 inch 为一纹理周期） */
  setGroundScroll(worldPosX, worldPosY, entityYawRad) {
    if (!this.groundTex) return;
    // Source (x, y) -> Three (x, -y) 地面坐标；每格 24 inch
    const tileWorld = 576 / 24; // 24 inch
    this.groundTex.offset.x = (worldPosX / tileWorld) % 1;
    this.groundTex.offset.y = (worldPosY / tileWorld) % 1;
    // 实体朝向变化时旋转 actorGroup（Source Z 轴）
    this.actorGroup.rotation.z = entityYawRad;
  }

  resize() {
    const w = Math.max(1, this.container.clientWidth);
    const h = Math.max(1, this.container.clientHeight);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h);
  }

  setCameraPreset(preset) {
    const map = {
      front:      { pos: [0, 38, 112],  tgt: [0, 34, 0] },
      front45:    { pos: [40, 42, 104], tgt: [0, 34, 0] },
      sideL:      { pos: [110, 36, 4],  tgt: [0, 34, 0] },
      back:       { pos: [0, 40, -112], tgt: [0, 34, 0] },
      skirtClose: { pos: [28, 30, 52],  tgt: [0, 26, 0] },
      footClose:  { pos: [36, 12, 34],  tgt: [0, 9, 0] },
    };
    const p = map[preset] || map.front45;
    this.camera.position.set(...p.pos);
    this.controls.target.set(...p.tgt);
    this.controls.update();
  }

  /**
   * 卸载旧模型并加载新模型几何体与材质
   * @param {object} meta - 后端 /api/model/load 返回的完整元数据
   * @param {ArrayBuffer} geomBuf - 后端 /api/model/{id}/geometry 返回的 LMG1 二进制缓冲
   */
  loadModel(meta, geomBuf) {
    this._clearModel();
    this.meta = meta;

    const dv = new DataView(geomBuf);
    const nVerts = dv.getUint32(4, true);
    const nIndices = dv.getUint32(8, true);

    let off = 16;
    const pos = new Float32Array(geomBuf, off, nVerts * 3); off += nVerts * 12;
    const norm = new Float32Array(geomBuf, off, nVerts * 3); off += nVerts * 12;
    const uv = new Float32Array(geomBuf, off, nVerts * 2); off += nVerts * 8;
    const skinIdx = new Uint16Array(geomBuf, off, nVerts * 4); off += nVerts * 8;
    const skinW = new Float32Array(geomBuf, off, nVerts * 4); off += nVerts * 16;
    const indices = new Uint32Array(geomBuf, off, nIndices);

    const geom = new THREE.BufferGeometry();
    geom.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    geom.setAttribute('normal', new THREE.BufferAttribute(norm, 3));
    geom.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
    geom.setAttribute('skinIndex', new THREE.Uint16BufferAttribute(skinIdx, 4));
    geom.setAttribute('skinWeight', new THREE.Float32BufferAttribute(skinW, 4));
    geom.setIndex(new THREE.BufferAttribute(indices, 1));

    const groups = meta.geometry.groups || [];
    const mats = [];
    this.materialEntries = [];

    const texLoader = new THREE.TextureLoader();

    for (let i = 0; i < groups.length; i++) {
      const g = groups[i];
      geom.addGroup(g.indexOffset, g.indexCount, i);

      const baseColor = ROLE_COLORS[g.role] ?? ROLE_COLORS.other;
      const isSkirt = g.role === 'skirt';
      const side = (g.noCull || isSkirt) ? THREE.DoubleSide : THREE.FrontSide;

      const contrastMat = new THREE.MeshStandardMaterial({
        color: baseColor,
        roughness: isSkirt ? 0.62 : 0.72,
        metalness: 0.05,
        side,
        wireframe: this.wireframe,
      });

      const xrayMat = new THREE.MeshStandardMaterial({
        color: isSkirt ? 0x7dd3fc : baseColor,
        roughness: 0.55,
        metalness: 0.05,
        side: THREE.DoubleSide,
        transparent: isSkirt,
        opacity: isSkirt ? this.skirtOpacity : 1.0,
        depthWrite: !isSkirt,
        wireframe: this.wireframe,
      });

      const texturedMat = new THREE.MeshStandardMaterial({
        color: g.hasTexture ? 0xffffff : baseColor,
        roughness: 0.78,
        metalness: 0.04,
        side: g.noCull || isSkirt || g.alphaTest || g.translucent ? THREE.DoubleSide : THREE.FrontSide,
        alphaTest: g.alphaTest ? 0.45 : 0.0,
        transparent: Boolean(g.translucent && !g.alphaTest),
        depthWrite: !Boolean(g.translucent && !g.alphaTest),
        wireframe: this.wireframe,
      });

      const texXrayMat = new THREE.MeshStandardMaterial({
        color: g.hasTexture ? 0xffffff : baseColor,
        roughness: 0.72,
        metalness: 0.04,
        side: THREE.DoubleSide,
        alphaTest: g.alphaTest ? 0.45 : 0.0,
        transparent: isSkirt || Boolean(g.translucent && !g.alphaTest),
        opacity: isSkirt ? this.skirtOpacity : 1.0,
        depthWrite: !isSkirt && !Boolean(g.translucent && !g.alphaTest),
        wireframe: this.wireframe,
      });

      const entry = {
        group: g,
        contrastMat,
        xrayMat,
        texturedMat,
        texXrayMat,
        texture: null,
      };
      this.materialEntries.push(entry);
      mats.push(this._selectMaterialForEntry(entry));

      // 异步懒加载原版 VTF 贴图（按 Source DirectX UV 约定 flipY = false！）
      if (g.hasTexture) {
        const url = `/api/model/${encodeURIComponent(meta.modelId)}/texture/${g.index}`;
        texLoader.load(url, (tex) => {
          // 若已切模型则立刻释放
          if (this.meta !== meta) {
            tex.dispose();
            return;
          }
          tex.flipY = false;
          tex.colorSpace = THREE.SRGBColorSpace;
          tex.wrapS = THREE.RepeatWrapping;
          tex.wrapT = THREE.RepeatWrapping;
          tex.anisotropy = 4;
          tex.needsUpdate = true;
          entry.texture = tex;
          entry.texturedMat.map = tex;
          entry.texturedMat.needsUpdate = true;
          entry.texXrayMat.map = tex;
          entry.texXrayMat.needsUpdate = true;
        });
      }
    }

    // 构造虚拟 Skeleton：我们直接手写 GPU boneMatrices（1:1 外部计算），彻底杜绝任何 Matrix4 自动覆写！
    const nBones = meta.boneCount;
    const dummyBones = [];
    const dummyInverses = [];
    for (let i = 0; i < nBones; i++) {
      dummyBones.push(new THREE.Bone());
      dummyInverses.push(new THREE.Matrix4());
    }
    this.skeleton = new THREE.Skeleton(dummyBones, dummyInverses);
    for (let i = 0; i < nBones; i++) {
      this.skeleton.boneMatrices[i * 16 + 0] = 1;
      this.skeleton.boneMatrices[i * 16 + 5] = 1;
      this.skeleton.boneMatrices[i * 16 + 10] = 1;
      this.skeleton.boneMatrices[i * 16 + 15] = 1;
    }
    this.skeleton.computeBoneTexture();
    // 禁用 Three.js 默认覆写，仅把外部 1:1 算好的 boneMatrices 同步到 GPU boneTexture
    const skel = this.skeleton;
    skel.update = () => {
      if (skel.boneTexture) skel.boneTexture.needsUpdate = true;
    };

    this.skinnedMesh = new THREE.SkinnedMesh(geom, mats);
    this.skinnedMesh.frustumCulled = false;
    // 关键！必须使用 DetachedBindMode，避免 Three.js 把 worldRoot.rotX(-90°) 混入 bindMatrix 扭曲骨骼空间！
    this.skinnedMesh.bindMode = THREE.DetachedBindMode;
    this.skinnedMesh.bind(this.skeleton, new THREE.Matrix4());
    this.actorGroup.add(this.skinnedMesh);

    this._buildSkeletonOverlay(meta);
    this.applyViewMode(this.viewMode);
  }

  _selectMaterialForEntry(entry) {
    if (this.viewMode === 'contrast') return entry.contrastMat;
    if (this.viewMode === 'xray_skirt') return entry.xrayMat;
    if (this.viewMode === 'textured_xray') return entry.texXrayMat;
    return entry.texturedMat;
  }

  applyViewMode(mode) {
    this.viewMode = mode;
    if (!this.skinnedMesh) return;
    this.skinnedMesh.material = this.materialEntries.map(e => this._selectMaterialForEntry(e));
  }

  setSkirtOpacity(op) {
    this.skirtOpacity = op;
    for (const e of this.materialEntries) {
      if (e.group.role === 'skirt') {
        e.xrayMat.opacity = op;
        e.texXrayMat.opacity = op;
      }
    }
  }

  setWireframe(enabled) {
    this.wireframe = enabled;
    for (const e of this.materialEntries) {
      e.contrastMat.wireframe = enabled;
      e.xrayMat.wireframe = enabled;
      e.texturedMat.wireframe = enabled;
      e.texXrayMat.wireframe = enabled;
    }
  }

  setOverlayOptions({ showSkeleton, showCones }) {
    if (showSkeleton !== undefined) this.showSkeleton = showSkeleton;
    if (showCones !== undefined) this.showCones = showCones;
    if (this.skelLines) this.skelLines.visible = this.showSkeleton;
    for (const m of this.boneMarkers) m.visible = this.showSkeleton;
    this.coneGroup.visible = this.showCones;
  }

  _buildSkeletonOverlay(meta) {
    const bones = meta.bones;
    const vrdSet = new Set(meta.vrdRules.filter(r => r.category === 'skirt').map(r => r.boneIndex));
    const jigSet = new Set(meta.jiggleRules.map(r => r.boneIndex));

    // 骨骼线段
    const segCount = bones.filter(b => b.parent >= 0).length;
    this.skelLinePos = new Float32Array(segCount * 2 * 3);
    this.skelLineCol = new Float32Array(segCount * 2 * 3);
    const lGeom = new THREE.BufferGeometry();
    lGeom.setAttribute('position', new THREE.BufferAttribute(this.skelLinePos, 3));
    lGeom.setAttribute('color', new THREE.BufferAttribute(this.skelLineCol, 3));
    this.skelLines = new THREE.LineSegments(
      lGeom,
      new THREE.LineBasicMaterial({ vertexColors: true, depthTest: false, transparent: true, opacity: 0.85 })
    );
    this.skelLines.renderOrder = 10;
    this.skelLines.visible = this.showSkeleton;
    this.overlayGroup.add(this.skelLines);

    // 可点击的 VRD & Jiggle 节点小球
    const sphereGeom = new THREE.SphereGeometry(0.65, 10, 8);
    this.boneMarkers = [];
    for (const b of bones) {
      const isVrd = vrdSet.has(b.index);
      const isJig = jigSet.has(b.index);
      if (!isVrd && !isJig) continue;
      const mat = new THREE.MeshBasicMaterial({
        color: isVrd ? 0xfacc15 : 0x38bdf8,
        depthTest: false,
        transparent: true,
        opacity: 0.92,
      });
      const mesh = new THREE.Mesh(sphereGeom, mat);
      mesh.userData = { boneIndex: b.index, isVrd, isJig };
      mesh.renderOrder = 12;
      mesh.visible = this.showSkeleton;
      this.overlayGroup.add(mesh);
      this.boneMarkers.push(mesh);
    }
  }

  _pickBone(e) {
    const rect = this.renderer.domElement.getBoundingClientRect();
    this.pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
    this.pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
    this.raycaster.setFromCamera(this.pointer, this.camera);
    const hits = this.raycaster.intersectObjects(this.boneMarkers, false);
    if (hits.length > 0 && this.callbacks.onBonePick) {
      this.callbacks.onBonePick(hits[0].object.userData.boneIndex);
    }
  }

  /**
   * 每帧更新 GPU 蒙皮矩阵与骨架/限角锥可视化
   * @param {Float32Array} skinMatrices - 长度 nBones*16 的列主序矩阵数组
   * @param {Float64Array[]} modelWorlds - 每根骨的模型空间 4x4 列主序矩阵
   * @param {Set<number>} highlightBones - 当前选中的骨骼索引集合
   * @param {Array<{boneIndex:number, goalMX:Float64Array, curMX:Float64Array, length:number, angleLimitDeg:number}>} coneItems
   */
  updateFrame(skinMatrices, modelWorlds, highlightBones, coneItems = []) {
    if (!this.skinnedMesh || !this.skeleton) return;
    this.skeleton.boneMatrices.set(skinMatrices);
    if (this.skeleton.boneTexture) {
      this.skeleton.boneTexture.needsUpdate = true;
    }

    // 更新骨架连线与节点
    if (this.showSkeleton && this.skelLines && this.meta) {
      const bones = this.meta.bones;
      const vrdSkirtSet = new Set(this.meta.vrdRules.filter(r => r.category === 'skirt').map(r => r.boneIndex));
      const jigSet = new Set(this.meta.jiggleRules.map(r => r.boneIndex));
      let idx = 0;
      for (let bi = 0; bi < bones.length; bi++) {
        const par = bones[bi].parent;
        if (par < 0) continue;
        const mp = modelWorlds[par];
        const mc = modelWorlds[bi];
        const o = idx * 6;
        this.skelLinePos[o + 0] = mp[12]; this.skelLinePos[o + 1] = mp[13]; this.skelLinePos[o + 2] = mp[14];
        this.skelLinePos[o + 3] = mc[12]; this.skelLinePos[o + 4] = mc[13]; this.skelLinePos[o + 5] = mc[14];

        let r = 0.45, g = 0.55, b = 0.72;
        if (highlightBones.has(bi)) { r = 1.0; g = 0.45; b = 0.1; }
        else if (vrdSkirtSet.has(bi)) { r = 0.98; g = 0.8; b = 0.12; }
        else if (jigSet.has(bi)) { r = 0.22; g = 0.74; b = 0.97; }
        this.skelLineCol[o + 0] = r; this.skelLineCol[o + 1] = g; this.skelLineCol[o + 2] = b;
        this.skelLineCol[o + 3] = r; this.skelLineCol[o + 4] = g; this.skelLineCol[o + 5] = b;
        idx++;
      }
      this.skelLines.geometry.attributes.position.needsUpdate = true;
      this.skelLines.geometry.attributes.color.needsUpdate = true;

      for (const mk of this.boneMarkers) {
        const bi = mk.userData.boneIndex;
        const m = modelWorlds[bi];
        mk.position.set(m[12], m[13], m[14]);
        const hi = highlightBones.has(bi);
        mk.scale.setScalar(hi ? 1.65 : 1.0);
        mk.material.color.setHex(hi ? 0xff5a1f : (mk.userData.isVrd ? 0xfacc15 : 0x38bdf8));
      }
    }

    // 更新选中 Jigglebone 的限角圆锥（严格沿 Source 骨骼 +Z 轴绘制！）
    if (this.showCones) {
      const seen = new Set();
      for (const item of coneItems) {
        seen.add(item.boneIndex);
        let obj = this.conePool.get(item.boneIndex);
        if (!obj) {
          obj = this._createConeHelper();
          this.conePool.set(item.boneIndex, obj);
          this.coneGroup.add(obj.root);
        }
        obj.root.visible = true;
        this._updateConeHelper(obj, item);
      }
      for (const [bi, obj] of this.conePool.entries()) {
        if (!seen.has(bi)) obj.root.visible = false;
      }
    }
  }

  _createConeHelper() {
    const root = new THREE.Group();
    // 单位圆锥（高 1，底半径 1）：顶点在原点 (0,0,0)，开口沿 +Z 伸展到 z=+1
    const coneGeom = new THREE.ConeGeometry(1, 1, 18, 1, true);
    // 默认 ConeGeometry 顶点在 +Y/2、底在 -Y/2 -> 旋转并平移使顶点在 (0,0,0)、底在 z=+1
    coneGeom.rotateX(-Math.PI / 2);
    coneGeom.translate(0, 0, 0.5);
    const coneMat = new THREE.MeshBasicMaterial({
      color: 0x38bdf8,
      wireframe: true,
      transparent: true,
      opacity: 0.42,
      depthTest: false,
    });
    const coneMesh = new THREE.Mesh(coneGeom, coneMat);
    coneMesh.renderOrder = 11;
    root.add(coneMesh);

    const goalPos = new Float32Array(6);
    const goalGeom = new THREE.BufferGeometry();
    goalGeom.setAttribute('position', new THREE.BufferAttribute(goalPos, 3));
    const goalLine = new THREE.Line(
      goalGeom,
      new THREE.LineBasicMaterial({ color: 0x4ade80, depthTest: false, transparent: true, opacity: 0.85 })
    );
    goalLine.renderOrder = 12;
    root.add(goalLine);

    const curPos = new Float32Array(6);
    const curGeom = new THREE.BufferGeometry();
    curGeom.setAttribute('position', new THREE.BufferAttribute(curPos, 3));
    const curLine = new THREE.Line(
      curGeom,
      new THREE.LineBasicMaterial({ color: 0xf43f5e, depthTest: false, transparent: true, opacity: 0.95 })
    );
    curLine.renderOrder = 13;
    root.add(curLine);

    return { root, coneMesh, goalLine, goalPos, curLine, curPos };
  }

  _updateConeHelper(obj, item) {
    const { goalMX, curMX, length, angleLimitDeg } = item;
    const len = Math.max(1.0, Math.min(length, 30.0));
    const ang = Math.max(1.0, Math.min(angleLimitDeg || 20.0, 82.0)) * Math.PI / 180;
    const r = Math.tan(ang) * len * 0.85;
    const h = len * 0.85;

    // 把 coneMesh 摆到 goalMX 的基座与朝向
    const m4 = new THREE.Matrix4().fromArray(goalMX);
    obj.coneMesh.matrixAutoUpdate = false;
    const scaleM = new THREE.Matrix4().makeScale(r, r, h);
    obj.coneMesh.matrix.copy(m4).multiply(scaleM);
    obj.coneMesh.visible = angleLimitDeg > 0.5;

    // 绿色线：goalForward 目标骨轴
    const bx = goalMX[12], by = goalMX[13], bz = goalMX[14];
    obj.goalPos[0] = bx; obj.goalPos[1] = by; obj.goalPos[2] = bz;
    obj.goalPos[3] = bx + goalMX[8] * len;
    obj.goalPos[4] = by + goalMX[9] * len;
    obj.goalPos[5] = bz + goalMX[10] * len;
    obj.goalLine.geometry.attributes.position.needsUpdate = true;

    // 红色线：Jiggle 当前真实摆动轴
    const cbx = curMX[12], cby = curMX[13], cbz = curMX[14];
    obj.curPos[0] = cbx; obj.curPos[1] = cby; obj.curPos[2] = cbz;
    obj.curPos[3] = cbx + curMX[8] * len;
    obj.curPos[4] = cby + curMX[9] * len;
    obj.curPos[5] = cbz + curMX[10] * len;
    obj.curLine.geometry.attributes.position.needsUpdate = true;
  }

  render() {
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }

  _clearModel() {
    if (this.skinnedMesh) {
      this.actorGroup.remove(this.skinnedMesh);
      this.skinnedMesh.geometry.dispose();
      this.skinnedMesh = null;
    }
    for (const e of this.materialEntries) {
      e.contrastMat.dispose();
      e.xrayMat.dispose();
      e.texturedMat.dispose();
      e.texXrayMat.dispose();
      if (e.texture) e.texture.dispose();
    }
    this.materialEntries = [];
    if (this.skelLines) {
      this.overlayGroup.remove(this.skelLines);
      this.skelLines.geometry.dispose();
      this.skelLines = null;
    }
    for (const m of this.boneMarkers) {
      this.overlayGroup.remove(m);
      m.material.dispose();
    }
    this.boneMarkers = [];
    for (const obj of this.conePool.values()) {
      this.coneGroup.remove(obj.root);
    }
    this.conePool.clear();
  }
}
