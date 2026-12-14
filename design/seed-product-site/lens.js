/* Seed 官网 · 态极底座内核（TSK-v8）的 3D 原理视图。
 *
 * 改造自 `.dsh-plugins/taiji-lens/src/scene.js`（零依赖 WebGL1：点/线两个着色器、环形与
 * 斐波那契球面布点、轨道相机）。结构与算子顺序取自仓库源码与
 * `.dsh-plugins/taiji-lens/docs/KERNEL-NOTES.md`：
 *
 *   受体环（alphabet_size = 257 的 one-hot）→ 三个皮层区 R0/R1/R2（region_sizes = 128/96/64）
 *   → 受体折叠 48 通道（motor_context_dim）→ 情节场（memory_units = 192）→ 字节马达环（257 维分布）
 *
 * 一拍的因果顺序（`TaijiFabric.step`，fabric.py:249-490）对应九个阶段：
 *   感受器编码 → 稀疏快预测 + 慢巩固 → 误差反投影 → 递归下一状态预测 → 延迟自上而下输入
 *   → 膜电位/抑制/阈值/痕迹 → 情节场共振读出 → 受体折叠 + 字节马达 → 原子安装下一状态
 *
 * 重要：这是**示意动画**。亮度由固定种子的演示序列按上述因果顺序推进，用来讲清
 * “谁把什么交给谁”，不是模型实时读数；真实读数见「研究进展」一节。
 */
(function () {
  'use strict';

  /* ---------- 极简矩阵工具 ---------- */

  function perspective(out, fovy, aspect, near, far) {
    const f = 1 / Math.tan(fovy / 2);
    out[0] = f / aspect; out[1] = 0; out[2] = 0; out[3] = 0;
    out[4] = 0; out[5] = f; out[6] = 0; out[7] = 0;
    out[8] = 0; out[9] = 0; out[10] = (far + near) / (near - far); out[11] = -1;
    out[12] = 0; out[13] = 0; out[14] = (2 * far * near) / (near - far); out[15] = 0;
    return out;
  }

  function lookAt(out, eye, center, up) {
    let z0 = eye[0] - center[0];
    let z1 = eye[1] - center[1];
    let z2 = eye[2] - center[2];
    let length = Math.hypot(z0, z1, z2) || 1;
    z0 /= length; z1 /= length; z2 /= length;
    let x0 = up[1] * z2 - up[2] * z1;
    let x1 = up[2] * z0 - up[0] * z2;
    let x2 = up[0] * z1 - up[1] * z0;
    length = Math.hypot(x0, x1, x2) || 1;
    x0 /= length; x1 /= length; x2 /= length;
    const y0 = z1 * x2 - z2 * x1;
    const y1 = z2 * x0 - z0 * x2;
    const y2 = z0 * x1 - z1 * x0;
    out[0] = x0; out[1] = y0; out[2] = z0; out[3] = 0;
    out[4] = x1; out[5] = y1; out[6] = z1; out[7] = 0;
    out[8] = x2; out[9] = y2; out[10] = z2; out[11] = 0;
    out[12] = -(x0 * eye[0] + x1 * eye[1] + x2 * eye[2]);
    out[13] = -(y0 * eye[0] + y1 * eye[1] + y2 * eye[2]);
    out[14] = -(z0 * eye[0] + z1 * eye[1] + z2 * eye[2]);
    out[15] = 1;
    return out;
  }

  function multiply(out, a, b) {
    for (let column = 0; column < 4; column += 1) {
      for (let row = 0; row < 4; row += 1) {
        out[column * 4 + row] =
          a[row] * b[column * 4] +
          a[4 + row] * b[column * 4 + 1] +
          a[8 + row] * b[column * 4 + 2] +
          a[12 + row] * b[column * 4 + 3];
      }
    }
    return out;
  }

  function projectPoint(out, matrix, point, width, height) {
    const x = point[0];
    const y = point[1];
    const z = point[2];
    const w = matrix[3] * x + matrix[7] * y + matrix[11] * z + matrix[15];
    if (w <= 1e-4) return null;
    const cx = (matrix[0] * x + matrix[4] * y + matrix[8] * z + matrix[12]) / w;
    const cy = (matrix[1] * x + matrix[5] * y + matrix[9] * z + matrix[13]) / w;
    out[0] = (cx * 0.5 + 0.5) * width;
    out[1] = (0.5 - cy * 0.5) * height;
    out[2] = w;
    return out;
  }

  /* ---------- 着色器 ---------- */

  const POINT_VERTEX = `
attribute vec3 aPosition;
attribute vec4 aColor;
attribute float aSize;
uniform mat4 uViewProjection;
uniform float uPointScale;
varying vec4 vColor;
void main() {
  vec4 view = uViewProjection * vec4(aPosition, 1.0);
  gl_Position = view;
  float attenuation = uPointScale / max(1.0, view.w);
  gl_PointSize = clamp(aSize * attenuation, 2.4, 26.0);
  vColor = aColor;
}`;

  const POINT_FRAGMENT = `
precision mediump float;
varying vec4 vColor;
void main() {
  vec2 offset = gl_PointCoord - vec2(0.5);
  float d = length(offset) * 2.0;
  if (d > 1.0) discard;
  float ring = smoothstep(1.0, 0.82, d) * smoothstep(0.5, 0.68, d);
  float core = smoothstep(0.62, 0.0, d);
  float glow = smoothstep(1.0, 0.45, d) * 0.18;
  float alpha = vColor.a * (core * 0.95 + ring * 0.85 + glow);
  if (alpha <= 0.004) discard;
  gl_FragColor = vec4(vColor.rgb + core * 0.18, alpha);
}`;

  const LINE_VERTEX = `
attribute vec3 aPosition;
attribute vec4 aColor;
uniform mat4 uViewProjection;
varying vec4 vColor;
void main() {
  gl_Position = uViewProjection * vec4(aPosition, 1.0);
  vColor = aColor;
}`;

  const LINE_FRAGMENT = `
precision mediump float;
varying vec4 vColor;
void main() {
  gl_FragColor = vColor;
}`;

  function compile(gl, type, source) {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
      const log = gl.getShaderInfoLog(shader);
      gl.deleteShader(shader);
      throw new Error(`shader compile failed: ${log}`);
    }
    return shader;
  }

  function createProgram(gl, vertexSource, fragmentSource) {
    const program = gl.createProgram();
    gl.attachShader(program, compile(gl, gl.VERTEX_SHADER, vertexSource));
    gl.attachShader(program, compile(gl, gl.FRAGMENT_SHADER, fragmentSource));
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
      throw new Error(`program link failed: ${gl.getProgramInfoLog(program)}`);
    }
    return program;
  }

  /* ---------- 布点 ---------- */

  function fibonacciSphere(count, radius, center) {
    const points = [];
    const golden = Math.PI * (3 - Math.sqrt(5));
    for (let index = 0; index < count; index += 1) {
      const y = count === 1 ? 0 : 1 - (index / (count - 1)) * 2;
      const radial = Math.sqrt(Math.max(0, 1 - y * y));
      const theta = golden * index;
      points.push([
        center[0] + Math.cos(theta) * radial * radius,
        center[1] + y * radius,
        center[2] + Math.sin(theta) * radial * radius,
      ]);
    }
    return points;
  }

  function ring(count, radius, y) {
    const points = [];
    for (let index = 0; index < count; index += 1) {
      const angle = (index / count) * Math.PI * 2;
      points.push([Math.cos(angle) * radius, y, Math.sin(angle) * radius]);
    }
    return points;
  }

  /** 固定种子伪随机：保证每次打开看到的演示序列一致。 */
  function mulberry32(seed) {
    let state = seed >>> 0;
    return function next() {
      state = (state + 0x6d2b79f5) >>> 0;
      let value = state;
      value = Math.imul(value ^ (value >>> 15), value | 1);
      value ^= value + Math.imul(value ^ (value >>> 7), value | 61);
      return ((value ^ (value >>> 14)) >>> 0) / 4294967296;
    };
  }

  /* ---------- 底座内核的结构常量（源码值，绘制按比例缩放） ---------- */

  const ALPHABET = 257;                // config.py: alphabet_size
  const REGION_SIZES = [64, 48, 32];   // config.py region_sizes = (128, 96, 64)，按 0.5 缩放绘制
  const MEMORY_UNITS = 64;             // config.py memory_units = 192，按比例缩放绘制
  const CHANNELS = 48;                 // motor_context_dim
  const REGION_X = [-2.15, 0, 2.15];
  const REGION_RADIUS = [1.5, 1.26, 1.02];

  const COLORS = {
    receptor: [0.35, 0.95, 0.86],
    regions: [
      [0.36, 0.78, 1.0],
      [0.62, 0.55, 1.0],
      [1.0, 0.52, 0.82],
    ],
    channels: [0.52, 0.82, 1.0],
    memory: [0.72, 0.92, 0.42],
    motor: [1.0, 0.76, 0.35],
    consolidation: [1.0, 0.62, 0.3],
    feedback: [0.62, 0.94, 0.6],
    cue: [0.42, 0.58, 0.4],
    evidence: [0.86, 0.96, 0.58],
  };

  const STAGE_IDS = [
    'sense', 'predict', 'error', 'recurrent', 'topdown', 'membrane', 'recall', 'motor', 'install',
  ];

  /** 每个阶段点亮哪些结构（points）与连线（edges）。 */
  const STAGE_ENERGY = {
    sense: { points: { receptor: 1.3 }, edges: { decode: 0.5 } },
    predict: { points: { regions: 0.8 }, edges: { decode: 1.3, consolidation: 1.2 } },
    error: { points: { regions: 0.9 }, edges: { decode: 1.4 } },
    recurrent: { points: { regions: 1.0 }, edges: { recurrent: 1.4 } },
    topdown: { points: { regions: 1.0 }, edges: { decode: 1.1 } },
    membrane: { points: { regions: 1.3 }, edges: { lateral: 1.2 } },
    recall: { points: { memory: 1.4 }, edges: { cue: 1.3, feedback: 1.3 } },
    motor: { points: { channels: 1.3, motor: 1.3 }, edges: { fold: 1.3, motor: 1.3, evidence: 1.1 } },
    install: { points: { receptor: 0.9, regions: 0.9, memory: 0.9, motor: 0.9 }, edges: {} },
  };

  const FOCUS = {
    all: { target: [0, 0.9, 0], distance: 9.8, pitch: 0.16 },
    sense: { target: [0, -1.3, 0], distance: 6.4, pitch: 0.5 },
    predict: { target: [-2.15, 0.1, 0], distance: 4.8, pitch: 0.14 },
    error: { target: [-2.15, 0.1, 0], distance: 4.6, pitch: 0.04 },
    recurrent: { target: [-2.15, 0.1, 0], distance: 4.6, pitch: 0.4 },
    topdown: { target: [0, 0.8, 0], distance: 6.0, pitch: 0.2 },
    membrane: { target: [0, 0.25, 0], distance: 5.8, pitch: 0.14 },
    recall: { target: [0, 2.3, 0], distance: 5.4, pitch: 0.2 },
    motor: { target: [0, 2.9, 0], distance: 7.4, pitch: 0.34 },
    install: { target: [0, 0.4, 0], distance: 8.0, pitch: 0.2 },
  };

  const FOCUS_WEIGHTS = {
    all: { receptor: 1, regions: [1, 1, 1], channels: 1, memory: 1, motor: 1 },
    sense: { receptor: 1.3, regions: [0.55, 0.5, 0.5], channels: 0.5, memory: 0.5, motor: 0.55 },
    predict: { receptor: 0.7, regions: [1.2, 0.8, 0.7], channels: 0.5, memory: 0.5, motor: 0.6 },
    error: { receptor: 0.8, regions: [1.2, 0.8, 0.7], channels: 0.5, memory: 0.5, motor: 0.6 },
    recurrent: { receptor: 0.55, regions: [1.2, 0.75, 0.62], channels: 0.5, memory: 0.5, motor: 0.55 },
    topdown: { receptor: 0.55, regions: [0.85, 1.12, 1.18], channels: 0.5, memory: 0.55, motor: 0.6 },
    membrane: { receptor: 0.75, regions: [1, 1, 1], channels: 0.6, memory: 0.62, motor: 0.62 },
    recall: { receptor: 0.5, regions: [0.62, 0.62, 0.62], channels: 0.6, memory: 1.35, motor: 0.62 },
    motor: { receptor: 0.5, regions: [0.62, 0.62, 0.62], channels: 1.25, memory: 0.7, motor: 1.3 },
    install: { receptor: 0.9, regions: [0.9, 0.9, 0.9], channels: 0.9, memory: 0.9, motor: 0.95 },
  };

  /* ---------- 场景 ---------- */

  function createLens(canvas) {
    const gl = canvas.getContext('webgl', { antialias: true, alpha: true, premultipliedAlpha: false });
    if (!gl) return null;

    const pointProgram = createProgram(gl, POINT_VERTEX, POINT_FRAGMENT);
    const lineProgram = createProgram(gl, LINE_VERTEX, LINE_FRAGMENT);
    const pointLocation = {
      position: gl.getAttribLocation(pointProgram, 'aPosition'),
      color: gl.getAttribLocation(pointProgram, 'aColor'),
      size: gl.getAttribLocation(pointProgram, 'aSize'),
      viewProjection: gl.getUniformLocation(pointProgram, 'uViewProjection'),
      pointScale: gl.getUniformLocation(pointProgram, 'uPointScale'),
    };
    const lineLocation = {
      position: gl.getAttribLocation(lineProgram, 'aPosition'),
      color: gl.getAttribLocation(lineProgram, 'aColor'),
      viewProjection: gl.getUniformLocation(lineProgram, 'uViewProjection'),
    };

    const random = mulberry32(20261214);

    /* --- 几何：受体环在下，皮层区居中，通道 / 情节场 / 马达环在上 --- */
    const structures = {
      receptor: { kind: 'receptor', positions: ring(ALPHABET, 3.3, -1.85), color: COLORS.receptor, size: 0.06 },
      regions: REGION_SIZES.map((size, index) => ({
        kind: 'regions',
        group: index,
        positions: fibonacciSphere(size, REGION_RADIUS[index], [REGION_X[index], 0.1, 0]),
        color: COLORS.regions[index],
        size: 0.115 - index * 0.012,
      })),
      channels: { kind: 'channels', positions: ring(CHANNELS, 2.55, 2.4), color: COLORS.channels, size: 0.07 },
      memory: { kind: 'memory', positions: fibonacciSphere(MEMORY_UNITS, 0.62, [0, 2.15, 0]), color: COLORS.memory, size: 0.07 },
      motor: { kind: 'motor', positions: ring(ALPHABET, 3.3, 3.7), color: COLORS.motor, size: 0.06 },
    };

    const pointPositions = [];
    const pointColors = [];
    const pointSizes = [];
    const pointMeta = [];
    const activity = [];

    const addPoints = (structure) => {
      structure.offset = pointMeta.length;
      structure.positions.forEach((position, index) => {
        pointPositions.push(position[0], position[1], position[2]);
        pointColors.push(structure.color[0], structure.color[1], structure.color[2], 0.2);
        pointSizes.push(structure.size);
        pointMeta.push({ kind: structure.kind, group: structure.group ?? -1, index, structure });
        activity.push(0);
      });
    };

    addPoints(structures.receptor);
    structures.regions.forEach(addPoints);
    addPoints(structures.channels);
    addPoints(structures.memory);
    addPoints(structures.motor);

    const pointCount = pointMeta.length;
    const pointPositionBuffer = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, pointPositionBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(pointPositions), gl.STATIC_DRAW);
    const pointColorArray = new Float32Array(pointColors);
    const pointSizeArray = new Float32Array(pointSizes);
    const pointBaseSize = Float32Array.from(pointSizes);
    const pointColorBuffer = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, pointColorBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, pointColorArray, gl.DYNAMIC_DRAW);
    const pointSizeBuffer = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, pointSizeBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, pointSizeArray, gl.DYNAMIC_DRAW);

    /* --- 参考线：环与区球壳的线框 --- */
    const guidePositions = [];
    const guideColors = [];
    const pushGuide = (from, to, color, alpha) => {
      guidePositions.push(from[0], from[1], from[2], to[0], to[1], to[2]);
      guideColors.push(color[0], color[1], color[2], alpha, color[0], color[1], color[2], alpha);
    };
    const pushCircle = (center, radius, axis, color, alpha, segments) => {
      const count = segments || 44;
      for (let segment = 0; segment < count; segment += 1) {
        const a0 = (segment / count) * Math.PI * 2;
        const a1 = ((segment + 1) / count) * Math.PI * 2;
        const at = (angle) => {
          const u = Math.cos(angle) * radius;
          const v = Math.sin(angle) * radius;
          if (axis === 'xz') return [center[0] + u, center[1], center[2] + v];
          if (axis === 'xy') return [center[0] + u, center[1] + v, center[2]];
          return [center[0], center[1] + u, center[2] + v];
        };
        pushGuide(at(a0), at(a1), color, alpha);
      }
    };
    const guideColor = [0.32, 0.42, 0.6];
    for (const y of [-1.85, 3.7]) {
      for (const radius of [1.9, 3.3]) pushCircle([0, y, 0], radius, 'xz', guideColor, 0.09, 48);
      for (let spoke = 0; spoke < 12; spoke += 1) {
        const angle = (spoke / 12) * Math.PI * 2;
        pushGuide([0, y, 0], [Math.cos(angle) * 3.3, y, Math.sin(angle) * 3.3], guideColor, 0.08);
      }
    }
    REGION_X.forEach((x, index) => {
      for (const axis of ['xy', 'xz', 'yz']) {
        pushCircle([x, 0.1, 0], REGION_RADIUS[index] * 1.02, axis, COLORS.regions[index], 0.12, 36);
      }
    });
    for (const axis of ['xy', 'xz', 'yz']) pushCircle([0, 2.15, 0], 0.64, axis, COLORS.memory, 0.11, 28);
    pushCircle([0, 2.4, 0], 2.55, 'xz', [0.4, 0.68, 0.94], 0.09, 48);
    const guideBuffer = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, guideBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(guidePositions), gl.STATIC_DRAW);
    const guideColorBuffer = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, guideColorBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(guideColors), gl.STATIC_DRAW);
    const guideVertexCount = guidePositions.length / 3;

    /* --- 连线：按内核的突触库方向采样 --- */
    const edgeSpecs = [];
    const sampleEdges = (fromStructure, toStructure, count, color, alphaScale, kind) => {
      for (let index = 0; index < count; index += 1) {
        const fromIndex = Math.floor(random() * fromStructure.positions.length);
        const toIndex = Math.floor(random() * toStructure.positions.length);
        edgeSpecs.push({
          from: fromStructure.positions[fromIndex],
          to: toStructure.positions[toIndex],
          color,
          alphaScale,
          kind,
          fromStructure,
          toStructure,
          fromIndex,
          toIndex,
        });
      }
    };
    const lowerOf = (index) => (index === 0 ? structures.receptor : structures.regions[index - 1]);
    structures.regions.forEach((region, index) => {
      // D_i：快译码器，从本区痕迹预测下层活动
      sampleEdges(region, lowerOf(index), 44, COLORS.regions[index], 0.5, 'decode');
      // C_i：慢巩固译码器（稠密、零初始化，只在睡眠重放写入），只画最强接触
      sampleEdges(region, lowerOf(index), 14, COLORS.consolidation, 0.6, 'consolidation');
      // R_i：递归转移，预测自身下一状态
      sampleEdges(region, region, 40, COLORS.regions[index], 0.3, 'recurrent');
      // L_i：侧向竞争
      sampleEdges(region, region, 24, COLORS.regions[index], 0.22, 'lateral');
    });
    // 受体库把皮层坐标折叠进 48 个共享通道
    structures.regions.forEach((region) => sampleEdges(region, structures.channels, 18, COLORS.channels, 0.5, 'fold'));
    // 通道 → 字节马达
    sampleEdges(structures.channels, structures.motor, 48, COLORS.motor, 0.42, 'motor');
    // 情节场 ↔ 皮层：线索进去，反馈延迟一拍回来
    structures.regions.forEach((region) => {
      sampleEdges(region, structures.memory, 4, COLORS.cue, 0.3, 'cue');
      sampleEdges(structures.memory, region, 4, COLORS.feedback, 0.55, 'feedback');
    });
    // 情节场 → 马达：被门控的动作证据加进 logits
    sampleEdges(structures.memory, structures.motor, 12, COLORS.evidence, 0.4, 'evidence');

    const edgePositionArray = new Float32Array(edgeSpecs.length * 6);
    edgeSpecs.forEach((edge, index) => {
      const base = index * 6;
      edgePositionArray[base] = edge.from[0];
      edgePositionArray[base + 1] = edge.from[1];
      edgePositionArray[base + 2] = edge.from[2];
      edgePositionArray[base + 3] = edge.to[0];
      edgePositionArray[base + 4] = edge.to[1];
      edgePositionArray[base + 5] = edge.to[2];
    });
    const edgePositionBuffer = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, edgePositionBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, edgePositionArray, gl.STATIC_DRAW);
    const edgeColorArray = new Float32Array(edgeSpecs.length * 8);
    const edgeColorBuffer = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, edgeColorBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, edgeColorArray, gl.DYNAMIC_DRAW);
    const edgeVertexCount = edgeSpecs.length * 2;

    /* --- 相机 --- */
    let width = 1;
    let height = 1;
    let pixelRatio = 1;
    let aspectScale = 1;
    const camera = {
      yaw: 0.6,
      pitch: 0.18,
      distance: FOCUS.all.distance,
      target: FOCUS.all.target.slice(),
      autoYaw: 0.045,
      auto: true,
      dragging: false,
      lastX: 0,
      lastY: 0,
      focusKey: 'all',
    };
    const projection = new Float32Array(16);
    const view = new Float32Array(16);
    const viewProjection = new Float32Array(16);
    const screenBuffer = [0, 0, 0];

    const pointer = { down: false };
    const onPointerDown = (event) => {
      pointer.down = true;
      camera.dragging = true;
      camera.lastX = event.clientX;
      camera.lastY = event.clientY;
      canvas.setPointerCapture?.(event.pointerId);
    };
    const onPointerMove = (event) => {
      if (!pointer.down) return;
      const dx = event.clientX - camera.lastX;
      const dy = event.clientY - camera.lastY;
      camera.lastX = event.clientX;
      camera.lastY = event.clientY;
      camera.yaw -= dx * 0.007;
      camera.pitch = Math.max(-1.2, Math.min(1.2, camera.pitch + dy * 0.006));
      camera.auto = false;
    };
    const onPointerUp = (event) => {
      pointer.down = false;
      camera.dragging = false;
      canvas.releasePointerCapture?.(event.pointerId);
    };
    canvas.addEventListener('pointerdown', onPointerDown);
    canvas.addEventListener('pointermove', onPointerMove);
    canvas.addEventListener('pointerup', onPointerUp);
    canvas.addEventListener('pointercancel', onPointerUp);
    canvas.addEventListener('pointerleave', onPointerUp);

    /* --- 演示驱动：一拍走完九个阶段 --- */
    const driver = {
      time: 0,
      stageIndex: 0,
      stageClock: 0,
      symbol: 0,
      tick: 0,
    };

    const anchorDefs = [
      { id: 'receptor', position: [-2.95, -1.85, 2.95] },
      { id: 'region0', position: [-3.25, 0.9, 0] },
      { id: 'region1', position: [0, -1.5, 0] },
      { id: 'region2', position: [3.25, 0.8, 0] },
      { id: 'channels', position: [-2.65, 2.4, 0] },
      { id: 'memory', position: [0.85, 2.5, 0] },
      { id: 'motor', position: [2.8, 3.7, 2.8] },
    ];
    const anchorScreens = [];

    const weightOf = (meta) => {
      const weights = FOCUS_WEIGHTS[camera.focusKey] || FOCUS_WEIGHTS.all;
      if (meta.kind === 'regions') return weights.regions[meta.group] ?? 1;
      return weights[meta.kind] ?? 1;
    };

    const structureActivity = (structure, index) => activity[structure.offset + index] || 0;

    function step(deltaSeconds) {
      driver.time += deltaSeconds;
      driver.stageClock += deltaSeconds;
      if (driver.stageClock >= 0.75) {
        driver.stageClock = 0;
        driver.stageIndex += 1;
        if (driver.stageIndex >= STAGE_IDS.length) {
          driver.stageIndex = 0;
          driver.tick += 1;
          driver.symbol = Math.floor(random() * 256);
        }
      }
      const stageId = STAGE_IDS[driver.stageIndex];
      const energy = STAGE_ENERGY[stageId] || { points: {}, edges: {} };

      // 感受器：one-hot，只有当前字节被点亮
      structures.receptor.positions.forEach((_, index) => {
        const cursor = structures.receptor.offset + index;
        const target = index === driver.symbol && (stageId === 'sense' || stageId === 'install') ? 1 : 0;
        activity[cursor] += (target - activity[cursor]) * Math.min(1, deltaSeconds * 8);
      });

      // 三个皮层区：自下而上逐区推进，各自的膜电位/痕迹有不同的时间常数
      structures.regions.forEach((region, groupIndex) => {
        const rate = 1 - Math.exp(-deltaSeconds / (0.16 + groupIndex * 0.1));
        const boost = energy.points.regions ?? 0;
        for (let index = 0; index < region.positions.length; index += 1) {
          const cursor = region.offset + index;
          const drive =
            0.22 +
            0.4 * Math.sin(driver.time * (2.1 - groupIndex * 0.4) + index * 0.37 + groupIndex) +
            boost * 0.35;
          activity[cursor] += (Math.max(0, drive) - activity[cursor]) * rate;
        }
      });

      // 通道：皮层状态折叠后的共享表示
      structures.channels.positions.forEach((_, index) => {
        const cursor = structures.channels.offset + index;
        const target = 0.3 + 0.35 * Math.sin(driver.time * 1.6 + index * 0.5) + (energy.points.channels ?? 0) * 0.4;
        activity[cursor] += (target - activity[cursor]) * Math.min(1, deltaSeconds * 4);
      });

      // 情节场：线索共振，慢速累积
      structures.memory.positions.forEach((_, index) => {
        const cursor = structures.memory.offset + index;
        const target = 0.25 + 0.3 * Math.sin(driver.time * 0.9 + index * 0.21) + (energy.points.memory ?? 0) * 0.45;
        activity[cursor] += (target - activity[cursor]) * Math.min(1, deltaSeconds * 2.2);
      });

      // 字节马达：下一个字节的分布，峰值落在预测符号附近
      structures.motor.positions.forEach((_, index) => {
        const cursor = structures.motor.offset + index;
        const distance = Math.min(Math.abs(index - driver.symbol), ALPHABET - Math.abs(index - driver.symbol));
        const peak = Math.exp(-(distance * distance) / 90);
        const target = (0.12 + peak * 0.75) * (0.6 + (energy.points.motor ?? 0) * 0.6);
        activity[cursor] += (target - activity[cursor]) * Math.min(1, deltaSeconds * 5);
      });

      if (camera.auto && !camera.dragging) {
        camera.yaw += camera.autoYaw * deltaSeconds;
      }
      const focus = FOCUS[camera.focusKey] || FOCUS.all;
      const ease = Math.min(1, deltaSeconds * 2.6);
      camera.distance += (focus.distance - camera.distance) * ease;
      camera.pitch += (focus.pitch - camera.pitch) * Math.min(1, deltaSeconds * 2);
      for (let axis = 0; axis < 3; axis += 1) {
        camera.target[axis] += (focus.target[axis] - camera.target[axis]) * ease;
      }
    }

    function draw() {
      gl.viewport(0, 0, canvas.width, canvas.height);
      gl.clearColor(0.03, 0.045, 0.075, 0);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE);
      gl.disable(gl.DEPTH_TEST);

      const aspect = width / Math.max(1, height);
      perspective(projection, (52 * Math.PI) / 180, aspect, 0.1, 100);
      const distance = camera.distance * aspectScale;
      const eye = [
        camera.target[0] + distance * Math.cos(camera.pitch) * Math.sin(camera.yaw),
        camera.target[1] + distance * Math.sin(camera.pitch),
        camera.target[2] + distance * Math.cos(camera.pitch) * Math.cos(camera.yaw),
      ];
      lookAt(view, eye, camera.target, [0, 1, 0]);
      multiply(viewProjection, projection, view);

      gl.useProgram(lineProgram);
      gl.uniformMatrix4fv(lineLocation.viewProjection, false, viewProjection);
      gl.bindBuffer(gl.ARRAY_BUFFER, guideBuffer);
      gl.enableVertexAttribArray(lineLocation.position);
      gl.vertexAttribPointer(lineLocation.position, 3, gl.FLOAT, false, 0, 0);
      gl.bindBuffer(gl.ARRAY_BUFFER, guideColorBuffer);
      gl.enableVertexAttribArray(lineLocation.color);
      gl.vertexAttribPointer(lineLocation.color, 4, gl.FLOAT, false, 0, 0);
      gl.drawArrays(gl.LINES, 0, guideVertexCount);

      if (edgeVertexCount > 0) {
        const stageEdges = STAGE_ENERGY[STAGE_IDS[driver.stageIndex]]?.edges || {};
        for (let index = 0; index < edgeSpecs.length; index += 1) {
          const edge = edgeSpecs[index];
          const fromValue = structureActivity(edge.fromStructure, edge.fromIndex);
          const toValue = structureActivity(edge.toStructure, edge.toIndex);
          const stageBoost = stageEdges[edge.kind] ?? 0;
          const energy = Math.min(1.5, 0.1 + fromValue * 0.9 + toValue * 0.6 + stageBoost * 0.7);
          const weight = Math.min(1.2, weightOf({ kind: edge.fromStructure.kind, group: edge.fromStructure.group ?? -1 }));
          const alpha = Math.min(0.62, (0.05 + energy * edge.alphaScale * 0.75) * Math.min(1.15, 0.35 + weight * 0.7));
          const base = index * 8;
          edgeColorArray[base] = edge.color[0];
          edgeColorArray[base + 1] = edge.color[1];
          edgeColorArray[base + 2] = edge.color[2];
          edgeColorArray[base + 3] = alpha * 0.45;
          edgeColorArray[base + 4] = edge.color[0];
          edgeColorArray[base + 5] = edge.color[1];
          edgeColorArray[base + 6] = edge.color[2];
          edgeColorArray[base + 7] = alpha;
        }
        gl.bindBuffer(gl.ARRAY_BUFFER, edgeColorBuffer);
        gl.bufferSubData(gl.ARRAY_BUFFER, 0, edgeColorArray);
        gl.bindBuffer(gl.ARRAY_BUFFER, edgePositionBuffer);
        gl.enableVertexAttribArray(lineLocation.position);
        gl.vertexAttribPointer(lineLocation.position, 3, gl.FLOAT, false, 0, 0);
        gl.bindBuffer(gl.ARRAY_BUFFER, edgeColorBuffer);
        gl.enableVertexAttribArray(lineLocation.color);
        gl.vertexAttribPointer(lineLocation.color, 4, gl.FLOAT, false, 0, 0);
        gl.drawArrays(gl.LINES, 0, edgeVertexCount);
      }

      for (let index = 0; index < pointCount; index += 1) {
        const meta = pointMeta[index];
        const value = activity[index];
        const vivid = Math.min(1, value * 2.2);
        const weight = weightOf(meta);
        const alpha = Math.min(1, (0.5 + vivid * 0.5) * Math.min(1.2, 0.3 + weight * 0.75));
        const scale = (1 + vivid * 1.35) * (0.85 + weight * 0.16);
        const base = index * 4;
        const color = meta.structure.color;
        pointColorArray[base] = color[0] + (1 - color[0]) * vivid * 0.3;
        pointColorArray[base + 1] = color[1] + (1 - color[1]) * vivid * 0.3;
        pointColorArray[base + 2] = color[2] + (1 - color[2]) * vivid * 0.3;
        pointColorArray[base + 3] = alpha;
        pointSizeArray[index] = pointBaseSize[index] * scale;
      }
      gl.bindBuffer(gl.ARRAY_BUFFER, pointColorBuffer);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, pointColorArray);
      gl.bindBuffer(gl.ARRAY_BUFFER, pointSizeBuffer);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, pointSizeArray);

      gl.useProgram(pointProgram);
      gl.uniformMatrix4fv(pointLocation.viewProjection, false, viewProjection);
      gl.uniform1f(pointLocation.pointScale, canvas.height / 2 / Math.tan((52 * Math.PI) / 360));
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.bindBuffer(gl.ARRAY_BUFFER, pointPositionBuffer);
      gl.enableVertexAttribArray(pointLocation.position);
      gl.vertexAttribPointer(pointLocation.position, 3, gl.FLOAT, false, 0, 0);
      gl.bindBuffer(gl.ARRAY_BUFFER, pointColorBuffer);
      gl.enableVertexAttribArray(pointLocation.color);
      gl.vertexAttribPointer(pointLocation.color, 4, gl.FLOAT, false, 0, 0);
      gl.bindBuffer(gl.ARRAY_BUFFER, pointSizeBuffer);
      gl.enableVertexAttribArray(pointLocation.size);
      gl.vertexAttribPointer(pointLocation.size, 1, gl.FLOAT, false, 0, 0);
      gl.drawArrays(gl.POINTS, 0, pointCount);

      anchorScreens.length = 0;
      for (const anchor of anchorDefs) {
        const projected = projectPoint(screenBuffer, viewProjection, anchor.position, width, height);
        if (!projected) continue;
        anchorScreens.push({ id: anchor.id, x: projected[0], y: projected[1] });
      }
    }

    return {
      resize(nextWidth, nextHeight, ratio) {
        width = Math.max(1, nextWidth);
        height = Math.max(1, nextHeight);
        pixelRatio = ratio || 1;
        // 窄画布（手机竖屏）按宽高比把相机拉远，保证整座结构完整可见
        aspectScale = Math.max(1, Math.min(1.7, 1.25 / (width / Math.max(1, height))));
        canvas.width = Math.round(width * pixelRatio);
        canvas.height = Math.round(height * pixelRatio);
        canvas.style.width = `${width}px`;
        canvas.style.height = `${height}px`;
      },
      setFocus(key) {
        camera.focusKey = FOCUS[key] ? key : 'all';
        camera.auto = true;
      },
      update(deltaSeconds) {
        step(deltaSeconds);
      },
      render() {
        draw();
      },
      anchors() {
        return anchorScreens;
      },
      dispose() {
        canvas.removeEventListener('pointerdown', onPointerDown);
        canvas.removeEventListener('pointermove', onPointerMove);
        canvas.removeEventListener('pointerup', onPointerUp);
        canvas.removeEventListener('pointercancel', onPointerUp);
        canvas.removeEventListener('pointerleave', onPointerUp);
        [pointPositionBuffer, pointColorBuffer, pointSizeBuffer, guideBuffer, guideColorBuffer,
          edgePositionBuffer, edgeColorBuffer].forEach((buffer) => gl.deleteBuffer(buffer));
        gl.deleteProgram(pointProgram);
        gl.deleteProgram(lineProgram);
        gl.getExtension('WEBGL_lose_context')?.loseContext();
      },
    };
  }

  window.SiteLens = { create: createLens };
})();
