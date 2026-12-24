// Lightweight pure WebGL1 3D Point Cloud Orbit Viewer (zero external dependencies)
export class PointCloudViewer {
  constructor(canvas) {
    this.canvas = canvas;
    this.gl = canvas.getContext('webgl', { antialias: true, preserveDrawingBuffer: false });
    this.count = 0;
    this.yaw = 0.65;
    this.pitch = 0.42;
    this.dist = 3.0;
    this.panX = 0;
    this.panY = 0;
    this.pointSize = 2.4;
    this.autoRotate = true;
    this.dragging = false;
    this.dragMode = 'orbit';
    this.lastX = 0;
    this.lastY = 0;
    this.bg = [0.055, 0.067, 0.094, 1.0];

    if (!this.gl) return;
    this._initGL();
    this._bindEvents();
    this._loop();
  }

  setTheme(isLight) {
    this.bg = isLight ? [0.955, 0.965, 0.980, 1.0] : [0.055, 0.067, 0.094, 1.0];
  }

  _initGL() {
    const gl = this.gl;
    const vs = `
      attribute vec3 aPos;
      attribute vec3 aCol;
      uniform mat4 uMvp;
      uniform float uSize;
      varying vec3 vCol;
      void main() {
        gl_Position = uMvp * vec4(aPos, 1.0);
        gl_PointSize = clamp(uSize / max(0.35, gl_Position.w * 0.42), 1.2, 8.0);
        vCol = aCol;
      }
    `;
    const fs = `
      precision mediump float;
      varying vec3 vCol;
      void main() {
        vec2 d = gl_PointCoord - vec2(0.5);
        if (dot(d, d) > 0.25) discard;
        gl_FragColor = vec4(vCol, 1.0);
      }
    `;
    const compile = (type, src) => {
      const sh = gl.createShader(type);
      gl.shaderSource(sh, src);
      gl.compileShader(sh);
      return sh;
    };
    const prog = gl.createProgram();
    gl.attachShader(prog, compile(gl.VERTEX_SHADER, vs));
    gl.attachShader(prog, compile(gl.FRAGMENT_SHADER, fs));
    gl.linkProgram(prog);
    gl.useProgram(prog);

    this.prog = prog;
    this.aPos = gl.getAttribLocation(prog, 'aPos');
    this.aCol = gl.getAttribLocation(prog, 'aCol');
    this.uMvp = gl.getUniformLocation(prog, 'uMvp');
    this.uSize = gl.getUniformLocation(prog, 'uSize');
    this.posBuf = gl.createBuffer();
    this.colBuf = gl.createBuffer();
    gl.enable(gl.DEPTH_TEST);
  }

  setPoints(xyzFloat32, rgbUint8, count) {
    if (!this.gl) return;
    const gl = this.gl;
    this.count = count;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.posBuf);
    gl.bufferData(gl.ARRAY_BUFFER, xyzFloat32, gl.STATIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.colBuf);
    gl.bufferData(gl.ARRAY_BUFFER, rgbUint8, gl.STATIC_DRAW);
  }

  resetCamera() {
    this.yaw = 0.65;
    this.pitch = 0.42;
    this.dist = 3.0;
    this.panX = 0;
    this.panY = 0;
  }

  _bindEvents() {
    const c = this.canvas;
    c.addEventListener('contextmenu', (e) => e.preventDefault());
    c.addEventListener('pointerdown', (e) => {
      this.dragging = true;
      this.autoRotate = false;
      this.dragMode = (e.button === 2 || e.shiftKey) ? 'pan' : 'orbit';
      this.lastX = e.clientX;
      this.lastY = e.clientY;
      c.setPointerCapture(e.pointerId);
    });
    c.addEventListener('pointermove', (e) => {
      if (!this.dragging) return;
      const dx = e.clientX - this.lastX;
      const dy = e.clientY - this.lastY;
      this.lastX = e.clientX;
      this.lastY = e.clientY;
      if (this.dragMode === 'orbit') {
        this.yaw += dx * 0.0075;
        this.pitch = Math.max(-1.48, Math.min(1.48, this.pitch + dy * 0.0075));
      } else {
        this.panX += dx * 0.0025 * this.dist;
        this.panY -= dy * 0.0025 * this.dist;
      }
    });
    const end = () => { this.dragging = false; };
    c.addEventListener('pointerup', end);
    c.addEventListener('pointercancel', end);
    c.addEventListener('wheel', (e) => {
      e.preventDefault();
      this.dist = Math.max(0.6, Math.min(10.0, this.dist * Math.exp(e.deltaY * 0.001)));
    }, { passive: false });
  }

  _buildMvp(aspect) {
    // Perspective * Translate(panX, panY, -dist) * RotX(pitch) * RotZ(yaw) (Z-up!)
    const f = 1.0 / Math.tan((45 * Math.PI / 180) / 2);
    const n = 0.05, far = 60.0;
    const P = new Float32Array([
      f / aspect, 0, 0, 0,
      0, f, 0, 0,
      0, 0, (far + n) / (n - far), -1,
      0, 0, (2 * far * n) / (n - far), 0,
    ]);
    const cy = Math.cos(this.yaw), sy = Math.sin(this.yaw);
    const cp = Math.cos(this.pitch), sp = Math.sin(this.pitch);
    // Z-up to Y-up view basis: x' = right, y' = up, z' = view
    const rx = [-sy, cy, 0];
    const ry = [-cy * sp, -sy * sp, cp];
    const rz = [cy * cp, sy * cp, sp];
    const V = new Float32Array([
      rx[0], ry[0], rz[0], 0,
      rx[1], ry[1], rz[1], 0,
      rx[2], ry[2], rz[2], 0,
      this.panX, this.panY, -this.dist, 1,
    ]);
    const out = new Float32Array(16);
    for (let col = 0; col < 4; col++) {
      for (let row = 0; row < 4; row++) {
        out[col * 4 + row] =
          P[0 * 4 + row] * V[col * 4 + 0] +
          P[1 * 4 + row] * V[col * 4 + 1] +
          P[2 * 4 + row] * V[col * 4 + 2] +
          P[3 * 4 + row] * V[col * 4 + 3];
      }
    }
    return out;
  }

  _loop() {
    const gl = this.gl;
    if (gl) {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = Math.max(1, Math.floor(this.canvas.clientWidth * dpr));
      const h = Math.max(1, Math.floor(this.canvas.clientHeight * dpr));
      if (this.canvas.width !== w || this.canvas.height !== h) {
        this.canvas.width = w;
        this.canvas.height = h;
        gl.viewport(0, 0, w, h);
      }
      if (this.autoRotate && this.count > 0) this.yaw += 0.0035;

      gl.clearColor(this.bg[0], this.bg[1], this.bg[2], this.bg[3]);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

      if (this.count > 0) {
        gl.useProgram(this.prog);
        gl.uniformMatrix4fv(this.uMvp, false, this._buildMvp(w / h));
        gl.uniform1f(this.uSize, this.pointSize * dpr);

        gl.bindBuffer(gl.ARRAY_BUFFER, this.posBuf);
        gl.enableVertexAttribArray(this.aPos);
        gl.vertexAttribPointer(this.aPos, 3, gl.FLOAT, false, 0, 0);

        gl.bindBuffer(gl.ARRAY_BUFFER, this.colBuf);
        gl.enableVertexAttribArray(this.aCol);
        gl.vertexAttribPointer(this.aCol, 3, gl.UNSIGNED_BYTE, true, 0, 0);

        gl.drawArrays(gl.POINTS, 0, this.count);
      }
    }
    requestAnimationFrame(() => this._loop());
  }
}
