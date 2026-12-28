import type { Models, Shape } from "../assets/meshes";
import { GPU_TABLES } from "./scene.hull?render";

const limits = {
  rover: 1, dumper: 1, titan: 1, cliff_abutment: 2, anchor_pin: 16, river_pillar: 3,
  box: 2100, girder: 300, timber: 288, bolt: 280, ring: 32, stone: 640,
  pine: 1400, bluff: 700, summit: 120,
} satisfies Record<Shape, number>;

const linear = Float32Array.from({ length: 256 }, (_, i) => (i / 255) ** 2.2);
const channel = (v: number) => linear[v & 255] ?? 0;
const stride = 20;

export function createGeometry(
  device: GPUDevice, models: Models, vertices: GPUBuffer, objects: GPUBuffer, index: GPUBuffer,
) {
  const { cooked, materials } = models;
  const { manifest, positions, normals, uvsColors, indices } = cooked.megaBuf;
  if (manifest.totalVertices > GPU_TABLES.Vertices.capacity) throw Error("Vertex budget exceeded");
  const nrm = normals.slice();
  const pos = positions.slice(), base = new Float32Array(pos.length), pbr = new Float32Array(pos.length);
  const rgba = new Uint32Array(uvsColors.buffer, uvsColors.byteOffset, uvsColors.length);
  for (let i = 0; i < pos.length; i += 4) {
    const slot = uvsColors[i + 3] ?? -1;
    pos[i + 3] = 0;
    if (slot === -1) {
      const color = rgba[i + 2] ?? 0;
      base.set([channel(color), channel(color >> 8), channel(color >> 16), 0.91], i);
    } else {
      const name = cooked.manifest.materialNames[slot];
      const mat = name && materials.get(name);
      if (!mat) throw Error("Bad material slot " + slot);
      if (mat.name.startsWith("wheel_")) {
        const x = Number(pos[i]);
        const dumper = mat.name.startsWith("wheel_dumper_");
        const titan = mat.name.startsWith("wheel_titan_");
        const reach = titan ? 2.27 : dumper ? 1.96 : 1.16;
        pos[i + 3] = dumper && x > -1.32 && x < 0 ? -0.68 : x < 0 ? -reach : reach;
        nrm[i + 3] = titan ? 0.84 : dumper ? 0.56 : 0.49;
      }
      base.set(mat.baseColorFactor, i);
      base[i + 3] = mat.roughnessFactor;
      pbr.set(mat.emissiveFactor, i);
      pbr[i + 3] = mat.metallicFactor;
    }
  }
  const cols = GPU_TABLES.Vertices.columns;
  device.queue.writeBuffer(vertices, cols.pos.relOffset, pos);
  device.queue.writeBuffer(vertices, cols.nrm.relOffset, nrm);
  device.queue.writeBuffer(vertices, cols.albedo.relOffset, base);
  device.queue.writeBuffer(vertices, cols.pbr.relOffset, pbr);
  device.queue.writeBuffer(index, 0, indices.buffer, indices.byteOffset, indices.byteLength);

  const groups = new Map<string, {
    mesh: typeof manifest.meshes[number]; start: number; limit: number; count: number; fixed: number;
  }>();
  let slots = 0;
  for (const [id, limit] of Object.entries(limits)) {
    const mesh = manifest.meshes.find((m) => m.name === id);
    if (!mesh) throw Error("Missing mesh " + id);
    groups.set(id, { mesh, start: slots, limit, count: 0, fixed: 0 });
    slots += limit;
  }
  const col = GPU_TABLES.Objects.columns.data;
  if (slots * stride * 4 > col.bytes) throw Error("Object budget exceeded");
  const data = new Float32Array(slots * stride);
  // Apply local pitch, roll in the plane of the truss, then yaw about world Y.
  function place(
    id: Shape, x: number, y: number, z: number,
    sx = 1, sy = sx, sz = sx, tint = 0xffffff, roll = 0, yaw = 0,
    rough = -1, metal = -1, glow = 0, pitch = 0, wheel = 0,
  ) {
    const group = groups.get(id);
    if (!group || group.count >= group.limit) throw Error("Instance budget exceeded for " + id);
    const i = (group.start + group.count++) * stride;
    const c = Math.cos(roll), s = Math.sin(roll), u = Math.cos(yaw), v = Math.sin(yaw);
    const h = Math.cos(pitch), k = Math.sin(pitch);
    data[i] = sx * u * c;
    data[i + 1] = sx * s;
    data[i + 2] = -sx * v * c;
    data[i + 3] = x;
    data[i + 4] = sy * (v * k - u * s * h);
    data[i + 5] = sy * c * h;
    data[i + 6] = sy * (v * s * h + u * k);
    data[i + 7] = y;
    data[i + 8] = sz * (v * h + u * s * k);
    data[i + 9] = -sz * c * k;
    data[i + 10] = sz * (u * h - v * s * k);
    data[i + 11] = z;
    data[i + 12] = channel(tint >> 16);
    data[i + 13] = channel(tint >> 8);
    data[i + 14] = channel(tint);
    data[i + 15] = glow;
    data[i + 16] = rough;
    data[i + 17] = metal;
    data[i + 18] = wheel;
  }
  function upload(rebuild: boolean) {
    for (const group of groups.values()) {
      const skip = rebuild ? 0 : group.fixed;
      if (group.count === skip) continue;
      const start = (group.start + skip) * stride;
      device.queue.writeBuffer(objects, col.relOffset + start * 4, data, start, (group.count - skip) * stride);
    }
  }
  return {
    place, upload,
    reset(rebuild: boolean) {
      for (const group of groups.values()) group.count = rebuild ? 0 : group.fixed;
    },
    freeze() {
      for (const group of groups.values()) group.fixed = group.count;
    },
    draw(pass: GPURenderPassEncoder) {
      pass.setIndexBuffer(index, "uint32");
      for (const { mesh, start, count } of groups.values()) {
        if (count) pass.drawIndexed(mesh.indexCount, count, mesh.indexOffset, mesh.vertexOffset, start);
      }
    },
  };
}

export type Place = ReturnType<typeof createGeometry>["place"];
