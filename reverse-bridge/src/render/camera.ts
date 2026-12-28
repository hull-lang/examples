import {
  computeCameraViewProj, mat4InvertInto, screenToWorldRayInto, type CameraRig,
} from "@hull-lang/engine/core/render/camera";

const homeYaw = 0.255;
const homePitch = 0.183;
const fov = 0.744;
const clamp = (v: number, a: number, b: number) => Math.max(a, Math.min(b, v));

export class OrbitCamera {
  readonly eye: [number, number, number] = [0, 0, 0];
  readonly basis = new Float32Array(9);
  readonly vp = new Float32Array(16);
  readonly inverse = new Float32Array(16);
  private readonly view = new Float32Array(16);
  private readonly projection = new Float32Array(16);
  private readonly origin = new Float32Array(3);
  private readonly direction = new Float32Array(3);
  private lens = fov;
  private yaw = homeYaw;
  private pitch = homePitch;
  private distance = 0;
  private centerX = 0;
  private centerY = 0;
  private centerZ = 0;
  private targetYaw = homeYaw;
  private targetPitch = homePitch;
  private zoomFactor = 1;
  private editing = false;
  private panX = 0;
  private panY = 0;
  private panZ = 0;

  home(editing = false) {
    // Frame the full height of both pin rails above the bottom controls.
    this.editing = editing;
    const yaw = editing ? 0.225 : homeYaw;
    this.targetYaw = yaw + Math.round((this.yaw - yaw) / (2 * Math.PI)) * 2 * Math.PI;
    this.targetPitch = editing ? 0.245 : homePitch;
    this.zoomFactor = 1;
    this.panX = this.panZ = 0;
    this.panY = editing ? 1.1 : 0;
  }

  orbit(dx: number, dy: number) {
    this.targetYaw -= dx * 0.006;
    this.targetPitch = clamp(this.targetPitch + dy * 0.005, -0.065, 1.43);
  }

  zoom(factor: number) {
    this.zoomFactor = clamp(this.zoomFactor * factor, 0.16, 2.25);
  }

  unitsPerPixel(height: number) {
    return 2 * this.distance * Math.tan(this.lens / 2) / height;
  }

  pan(dx: number, dy: number, height: number) {
    const unit = this.unitsPerPixel(height);
    const { basis: b } = this;
    this.panX = clamp(this.panX + unit * (dy * (b[3] ?? 0) - dx * (b[0] ?? 0)), -46, 46);
    this.panY = clamp(this.panY + unit * dy * (b[4] ?? 0), -12, 19);
    this.panZ = clamp(this.panZ + unit * (dy * (b[5] ?? 0) - dx * (b[2] ?? 0)), -15, 15);
  }

  update(aspect: number, gap: number, rise: number, dt: number, instant = false) {
    const lerp = instant || !this.distance ? 1 : 1 - Math.exp(-16 * dt);
    const width = (gap + 12) * 1.19;
    const fitHeight = this.editing ? 24 + Math.abs(rise) * 1.3 : 23 + Math.abs(rise) * 0.6;
    const fit = Math.max(fitHeight, width / Math.max(aspect, 1.46)) / (2 * Math.tan(fov / 2));
    this.lens = 2 * Math.atan(Math.max(width / aspect, fitHeight) / (2 * fit));
    this.distance += (clamp(fit * this.zoomFactor, 5, 180) - this.distance) * lerp;
    this.yaw += (this.targetYaw - this.yaw) * lerp;
    this.pitch += (this.targetPitch - this.pitch) * lerp;
    this.centerX += (this.panX - this.centerX) * lerp;
    this.centerY += (this.panY + rise * 0.5 - 1.62 - this.centerY) * lerp;
    this.centerZ += (this.panZ - this.centerZ) * lerp;
    const pitch = Math.max(this.pitch, 0.48 * Math.abs(Math.sin(this.yaw)) - 0.13);
    const radius = this.distance * Math.cos(pitch);
    this.eye[0] = this.centerX + radius * Math.sin(this.yaw);
    this.eye[1] = Math.max(-9.1, this.centerY + this.distance * Math.sin(pitch));
    this.eye[2] = this.centerZ + radius * Math.cos(this.yaw);
    const rig: CameraRig = {
      kind: "perspective", aspect, fovRad: this.lens, near: Math.max(0.1, this.distance - gap * 0.5 - 26), far: 480,
      eyeX: this.eye[0], eyeY: this.eye[1], eyeZ: this.eye[2],
      targetX: this.centerX, targetY: this.centerY, targetZ: this.centerZ,
    };
    computeCameraViewProj(this.view, this.projection, this.vp, rig, this.basis);
    mat4InvertInto(this.inverse, this.vp);
  }

  // Both abutments have matching sockets on the near and far truss.
  wallPoint(ndcX: number, ndcY: number) {
    screenToWorldRayInto(this.origin, this.direction, ndcX, ndcY, this.inverse);
    const dz = this.direction[2] ?? 0;
    if (Math.abs(dz) < 0.03) return null;
    const z = this.eye[2] >= 0 ? 2.21 : -2.21;
    const t = (z - (this.origin[2] ?? 0)) / dz;
    if (t <= 0) return null;
    return {
      x: (this.origin[0] ?? 0) + t * (this.direction[0] ?? 0),
      y: (this.origin[1] ?? 0) + t * (this.direction[1] ?? 0),
    };
  }
}
