/* Seed 官网 · 态极 V6 事件图的 3D 原理视图。
 *
 * 改造自 `.dsh-plugins/taiji-lens/src/scene.js`（同样是零依赖 WebGL1：点 + 线两个着色器、
 * 环形/球面布点、轨道相机）。原版画的是前代底座内核（受体环 / 字节场 / R0–R2 皮层区 / 马达环），
 * 这里按当前主线 `taiji-native-event-graph-v6` 重新组织结构：
 *
 *   输入字节环 → 字节器官（4 字节 patch）→ 共享加法事件总线 → 四个时间尺度事件群
 *   → 工作缓冲滑窗 → 证据记忆 → 共同读出与三个头 → 类型化动作提案 / 回执
 *
 * 重要：这是**示意动画**。演示驱动用固定种子的伪随机序列按 V6 的数据流方向推进亮度，
 * 用来讲清“谁把什么交给谁”，不是模型实时读数；真实读数见「研究进展」一节。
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

  function ring(count, radius, y, center) {
    const points = [];
    for (let index = 0; index < count; index += 1) {
      const angle = (index / count) * Math.PI * 2;
      points.push([
        (center ? center[0] : 0) + Math.cos(angle) * radius,
        y,
        (center ? center[2] : 0) + Math.sin(angle) * radius,
      ]);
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

  /* ---------- 结构定义（V6） ---------- */

  const COLORS = {
    bytes: [0.86, 0.92, 0.84],
    organ: [0.72, 0.85, 0.47],
    bus: [0.91, 0.47, 0.27],
    groups: [
      [0.5, 0.84, 0.76],
      [0.44, 0.71, 0.91],
      [0.66, 0.55, 0.94],
      [0.94, 0.56, 0.71],
    ],
    buffer: [0.8, 0.85, 0.78],
    memory: [0.72, 0.85, 0.47],
    readout: [0.94, 0.69, 0.35],
    action: [0.91, 0.47, 0.27],
  };

  const TAUS = [0.1, 1, 10, 100];
  const GROUP_X = [-2.7, -0.9, 0.9, 2.7];
  const GROUP_RADIUS = [0.92, 0.88, 0.84, 0.8];
  const GROUP_UNITS = [72, 72, 72, 72];

  const FOCUS = {
    all: { target: [0, -0.1, 0], distance: 7.3, pitch: 0.16, weights: { bytes: 1, organ: 1, bus: 1, groups: [1, 1, 1, 1], buffer: 1, memory: 1, readout: 1, action: 1 } },
    input: { target: [0, 1.7, 0], distance: 5.2, pitch: 0.32, weights: { bytes: 1.25, organ: 1.25, bus: 0.55, groups: [0.5, 0.5, 0.5, 0.5], buffer: 0.45, memory: 0.45, readout: 0.45, action: 0.45 } },
    bus: { target: [0, 0.8, 0], distance: 5.6, pitch: 0.22, weights: { bytes: 0.6, organ: 0.9, bus: 1.3, groups: [0.72, 0.72, 0.72, 0.72], buffer: 0.5, memory: 0.5, readout: 0.5, action: 0.5 } },
    groups: { target: [0, 0, 0], distance: 5.4, pitch: 0.2, weights: { bytes: 0.45, organ: 0.5, bus: 0.8, groups: [1.25, 1.25, 1.25, 1.25], buffer: 0.55, memory: 0.5, readout: 0.5, action: 0.45 } },
    buffer: { target: [0, -0.7, 0], distance: 5.2, pitch: 0.24, weights: { bytes: 0.4, organ: 0.45, bus: 0.6, groups: [0.6, 0.6, 0.6, 0.6], buffer: 1.3, memory: 0.8, readout: 0.5, action: 0.4 } },
    memory: { target: [0, -1.4, 0], distance: 5.0, pitch: 0.2, weights: { bytes: 0.4, organ: 0.45, bus: 0.55, groups: [0.55, 0.55, 0.55, 0.55], buffer: 0.75, memory: 1.35, readout: 0.7, action: 0.5 } },
    action: { target: [0, -2.1, 0], distance: 5.6, pitch: 0.26, weights: { bytes: 0.4, organ: 0.45, bus: 0.5, groups: [0.5, 0.5, 0.5, 0.5], buffer: 0.5, memory: 0.8, readout: 1.2, action: 1.3 } },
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

    const random = mulberry32(20261210);

    /* --- 几何 --- */
    const structures = {
      bytes: { kind: 'bytes', positions: ring(259, 2.6, 2.2), color: COLORS.bytes, size: 0.055 },
      organ: { kind: 'organ', positions: fibonacciSphere(40, 0.42, [0, 1.6, 0]), color: COLORS.organ, size: 0.075 },
      bus: { kind: 'bus', positions: ring(72, 2.4, 1.05), color: COLORS.bus, size: 0.07 },
      groups: GROUP_X.map((x, index) => ({
        kind: 'groups',
        group: index,
        positions: fibonacciSphere(GROUP_UNITS[index], GROUP_RADIUS[index], [x, 0, 0]),
        color: COLORS.groups[index],
        size: 0.1,
      })),
      buffer: {
        kind: 'buffer',
        positions: ring(28, 2.1, -0.8).concat(ring(28, 1.85, -0.95)),
        color: COLORS.buffer,
        size: 0.065,
      },
      memory: { kind: 'memory', positions: fibonacciSphere(56, 0.55, [0, -1.4, 0]), color: COLORS.memory, size: 0.075 },
      readout: {
        kind: 'readout',
        positions: [-0.62, 0, 0.62].reduce(
          (all, x) => all.concat(fibonacciSphere(10, 0.26, [x, -1.95, 0])),
          [],
        ),
        color: COLORS.readout,
        size: 0.08,
      },
      action: { kind: 'action', positions: ring(28, 1.5, -2.45), color: COLORS.action, size: 0.075 },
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

    addPoints(structures.bytes);
    addPoints(structures.organ);
    addPoints(structures.bus);
    structures.groups.forEach(addPoints);
    addPoints(structures.buffer);
    addPoints(structures.memory);
    addPoints(structures.readout);
    addPoints(structures.action);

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

    /* --- 参考线：环与球壳的线框 --- */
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
    const guideColor = [0.42, 0.56, 0.5];
    pushCircle([0, 2.2, 0], 2.6, 'xz', guideColor, 0.12, 64);
    pushCircle([0, 1.05, 0], 2.4, 'xz', COLORS.bus, 0.1, 64);
    pushCircle([0, -0.8, 0], 2.1, 'xz', guideColor, 0.09, 56);
    pushCircle([0, -2.45, 0], 1.5, 'xz', COLORS.action, 0.1, 48);
    GROUP_X.forEach((x, index) => {
      for (const axis of ['xy', 'xz', 'yz']) {
        pushCircle([x, 0, 0], GROUP_RADIUS[index] * 1.02, axis, COLORS.groups[index], 0.1, 32);
      }
    });
    pushCircle([0, -1.4, 0], 0.57, 'xz', COLORS.memory, 0.1, 28);
    const guideBuffer = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, guideBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(guidePositions), gl.STATIC_DRAW);
    const guideColorBuffer = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, guideColorBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(guideColors), gl.STATIC_DRAW);
    const guideVertexCount = guidePositions.length / 3;

    /* --- 连线：按数据流方向采样 --- */
    const edgeSpecs = [];
    const sampleEdges = (fromStructure, toStructure, count, color, alphaScale, kind) => {
      for (let index = 0; index < count; index += 1) {
        const from = fromStructure.positions[Math.floor(random() * fromStructure.positions.length)];
        const to = toStructure.positions[Math.floor(random() * toStructure.positions.length)];
        edgeSpecs.push({
          from,
          to,
          color,
          alphaScale,
          kind,
          fromStructure,
          toStructure,
          fromIndex: Math.floor(random() * fromStructure.positions.length),
          toIndex: Math.floor(random() * toStructure.positions.length),
        });
      }
    };
    sampleEdges(structures.bytes, structures.organ, 56, COLORS.bytes, 0.5, 'input');
    sampleEdges(structures.organ, structures.bus, 44, COLORS.organ, 0.55, 'input');
    structures.groups.forEach((group, index) => {
      sampleEdges(structures.bus, group, 36, COLORS.groups[index], 0.5, 'bus');
      sampleEdges(group, group, 40, COLORS.groups[index], 0.34, 'recurrent');
      sampleEdges(group, structures.buffer, 16, COLORS.groups[index], 0.4, 'buffer');
      sampleEdges(group, structures.readout, 12, COLORS.groups[index], 0.42, 'readout');
    });
    sampleEdges(structures.buffer, structures.memory, 36, COLORS.buffer, 0.45, 'memory');
    sampleEdges(structures.memory, structures.readout, 24, COLORS.memory, 0.5, 'readout');
    sampleEdges(structures.readout, structures.action, 22, COLORS.readout, 0.55, 'action');
    sampleEdges(structures.action, structures.memory, 10, COLORS.action, 0.4, 'receipt');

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
    const camera = {
      yaw: 0.62,
      pitch: 0.16,
      distance: FOCUS.all.distance,
      target: FOCUS.all.target.slice(),
      autoYaw: 0.05,
      auto: true,
      dragging: false,
      lastX: 0,
      lastY: 0,
      focus: FOCUS.all,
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

    /* --- 演示驱动：按 V6 的数据流推进亮度 --- */
    const driver = {
      time: 0,
      patchTimer: 0,
      patchIndex: 0,
      patchBytes: [],
      receiptTimer: 0,
      growthTimer: 0,
      growthGroup: 0,
      growthFlash: 0,
      revoked: [],
    };

    const anchorDefs = [
      { id: 'bytes', position: [2.6, 2.2, 0] },
      { id: 'organ', position: [0.45, 1.6, 0] },
      { id: 'bus', position: [-2.4, 1.05, 0] },
      { id: 'groups', position: [3.45, 0, 0] },
      { id: 'buffer', position: [-2.1, -0.8, 0] },
      { id: 'memory', position: [0.6, -1.4, 0] },
      { id: 'readout', position: [-0.9, -1.95, 0] },
      { id: 'action', position: [1.5, -2.45, 0] },
    ];
    const anchorScreens = [];

    const weightOf = (meta) => {
      const weights = camera.focus.weights;
      if (meta.kind === 'groups') return weights.groups[meta.group] ?? 1;
      return weights[meta.kind] ?? 1;
    };

    const structureActivity = (structure, index) => activity[structure.offset + index] || 0;

    function step(deltaSeconds) {
      driver.time += deltaSeconds;
      driver.patchTimer += deltaSeconds;
      driver.receiptTimer += deltaSeconds;
      driver.growthTimer += deltaSeconds;

      // 一次 patch：4 个字节 → 器官 → 总线
      if (driver.patchTimer > 0.16) {
        driver.patchTimer = 0;
        driver.patchIndex = Math.floor(random() * 255);
        driver.patchBytes = [0, 1, 2, 3].map((offset) => (driver.patchIndex + offset) % 256);
        driver.patchBytes.forEach((byteIndex) => {
          activity[structures.bytes.offset + byteIndex] = 1;
        });
        const organIndex = Math.floor(random() * structures.organ.positions.length);
        activity[structures.organ.offset + organIndex] = 1;
        for (let index = 0; index < 6; index += 1) {
          const busIndex = Math.floor(random() * structures.bus.positions.length);
          activity[structures.bus.offset + busIndex] = 0.9;
        }
      }

      // 四个事件群按各自时间常数积分：快群立刻跟上，慢群几乎不动
      structures.groups.forEach((group, groupIndex) => {
        const tau = TAUS[groupIndex];
        const rate = 1 - Math.exp(-deltaSeconds / (0.12 + tau * 0.05));
        const drive = 0.55 + 0.45 * Math.sin(driver.time * (2.4 - groupIndex * 0.45) + groupIndex);
        for (let index = 0; index < group.positions.length; index += 1) {
          const cursor = group.offset + index;
          const target = drive * (0.25 + 0.75 * random());
          activity[cursor] += (target - activity[cursor]) * rate;
        }
      });

      // 工作缓冲：滑窗保留最近若干事件
      for (let index = 0; index < structures.buffer.positions.length; index += 1) {
        const cursor = structures.buffer.offset + index;
        const window = Math.max(0, 1 - Math.abs(index / structures.buffer.positions.length - (driver.time * 0.12) % 1) * 3);
        activity[cursor] += (window * 0.8 - activity[cursor]) * Math.min(1, deltaSeconds * 4);
      }

      // 证据记忆：缓慢累积，偶尔按来源撤销一条
      if (driver.receiptTimer > 2.6) {
        driver.receiptTimer = 0;
        const writeIndex = Math.floor(random() * structures.memory.positions.length);
        activity[structures.memory.offset + writeIndex] = 1;
        if (driver.revoked.length > 5) driver.revoked.shift();
        driver.revoked.push(writeIndex);
      }
      structures.memory.positions.forEach((_, index) => {
        const cursor = structures.memory.offset + index;
        activity[cursor] *= 1 - Math.min(1, deltaSeconds * 0.35);
      });

      // 读出与动作提案
      structures.readout.positions.forEach((_, index) => {
        const cursor = structures.readout.offset + index;
        const target = 0.35 + 0.4 * Math.sin(driver.time * 1.7 + index);
        activity[cursor] += (target - activity[cursor]) * Math.min(1, deltaSeconds * 3);
      });
      if (driver.receiptTimer < 0.25) {
        const actionIndex = Math.floor(random() * structures.action.positions.length);
        activity[structures.action.offset + actionIndex] = 1;
      }
      structures.action.positions.forEach((_, index) => {
        const cursor = structures.action.offset + index;
        activity[cursor] *= 1 - Math.min(1, deltaSeconds * 1.6);
      });

      // 生长：按需给某个事件群加一批新单元（出生瞬间不改变输出，随后逐步点亮）
      if (driver.growthTimer > 7.5) {
        driver.growthTimer = 0;
        driver.growthGroup = (driver.growthGroup + 1) % structures.groups.length;
        driver.growthFlash = 1;
      }
      driver.growthFlash = Math.max(0, driver.growthFlash - deltaSeconds * 0.6);

      // 输入字节快速衰减
      structures.bytes.positions.forEach((_, index) => {
        const cursor = structures.bytes.offset + index;
        activity[cursor] *= 1 - Math.min(1, deltaSeconds * 5);
      });
      structures.organ.positions.forEach((_, index) => {
        const cursor = structures.organ.offset + index;
        activity[cursor] *= 1 - Math.min(1, deltaSeconds * 3);
      });
      structures.bus.positions.forEach((_, index) => {
        const cursor = structures.bus.offset + index;
        activity[cursor] *= 1 - Math.min(1, deltaSeconds * 2.2);
      });

      if (camera.auto && !camera.dragging) {
        camera.yaw += camera.autoYaw * deltaSeconds;
      }
      const ease = Math.min(1, deltaSeconds * 2.6);
      camera.distance += (camera.focus.distance - camera.distance) * ease;
      camera.pitch += (camera.focus.pitch - camera.pitch) * Math.min(1, deltaSeconds * 2);
      for (let axis = 0; axis < 3; axis += 1) {
        camera.target[axis] += (camera.focus.target[axis] - camera.target[axis]) * ease;
      }
    }

    function draw() {
      gl.viewport(0, 0, canvas.width, canvas.height);
      gl.clearColor(0.035, 0.09, 0.075, 0);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE);
      gl.disable(gl.DEPTH_TEST);

      const aspect = width / Math.max(1, height);
      perspective(projection, (52 * Math.PI) / 180, aspect, 0.1, 100);
      const eye = [
        camera.target[0] + camera.distance * Math.cos(camera.pitch) * Math.sin(camera.yaw),
        camera.target[1] + camera.distance * Math.sin(camera.pitch),
        camera.target[2] + camera.distance * Math.cos(camera.pitch) * Math.cos(camera.yaw),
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
        for (let index = 0; index < edgeSpecs.length; index += 1) {
          const edge = edgeSpecs[index];
          const fromValue = structureActivity(edge.fromStructure, edge.fromIndex);
          const toValue = structureActivity(edge.toStructure, edge.toIndex);
          const energy = Math.min(1.4, 0.1 + fromValue * 0.9 + toValue * 0.6);
          const weight = Math.min(1.2, weightOf({ kind: edge.fromStructure.kind, group: edge.fromStructure.group ?? -1 }));
          const alpha = Math.min(0.6, (0.05 + energy * edge.alphaScale * 0.75) * Math.min(1.15, 0.35 + weight * 0.7));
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
        const growth = meta.kind === 'groups' && meta.group === driver.growthGroup ? driver.growthFlash * 0.5 : 0;
        const scale = (1 + vivid * 1.35 + growth) * (0.85 + weight * 0.16);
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
        canvas.width = Math.round(width * pixelRatio);
        canvas.height = Math.round(height * pixelRatio);
        canvas.style.width = `${width}px`;
        canvas.style.height = `${height}px`;
      },
      setFocus(key) {
        camera.focus = FOCUS[key] || FOCUS.all;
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
