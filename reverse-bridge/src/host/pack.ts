import { GPU_TABLES, STRUCT_SIZES } from "../sim/swarm.hull?compute";
import type { HullProgram } from "../sim/step.hull?wasm";

const { Fleet, Nodes, Links, Plans } = GPU_TABLES;
export const capacity = Fleet.capacity;
export const standardWidth = capacity / 2;
const { shape, point, edge, packed_ends } = Plans.columns;

// Emit dense first-incidence indices and keep the active members in slab
// order. All spring constants, adjacency and transient state expand on GPU.
export function createPack(width: number) {
  const site = new Float32Array(STRUCT_SIZES.SiteUniform / 4);
  const data = new ArrayBuffer(Plans.byteLength);
  const heads = new Float32Array(data, shape.relOffset, shape.bytes / 4);
  const nodes = new Float32Array(data, point.relOffset, point.bytes / 4);
  const keys = new Uint16Array(data, packed_ends.relOffset, packed_ends.bytes / 2);
  const values = new Float32Array(data, edge.relOffset, edge.bytes / 4);
  const indices = new Int32Array(Nodes.capacity / capacity);
  let joints = 0, members = 0;

  function prepare({ tables, actions }: HullProgram, begin = 0, end: number = width) {
    const { Lab, Clock, Joints, Beams, Trial } = tables;
    if (begin === 0) {
      const gap = Lab.gap[0] ?? 0, rise = Lab.rise[0] ?? 0;
      site.set([gap, rise, Lab.mass[0] ?? 0, Lab.river[0] ?? 0, Lab.budget[0] ?? 0,
        Lab.rules[0] ?? 0, 0, Clock.sim_dt[0] ?? 0]);
      for (let p = 0; p < 3; p++) {
        const t = Lab.pier_t[p] ?? 0, d = Lab.pier_depth[p] ?? 0;
        site[8 + p] = d ? Math.fround(t - 0.5) * gap : 1000;
        site[12 + p] = Math.fround(t * rise) - d;
      }
      site[11] = Number(Lab.pier_depth.some(Boolean));
      joints = 0;
      members = 0;
    }
    for (let i = begin; i < end; i++) {
      actions.propose_graph(i);
      const first = joints, start = members;
      let road = 0;
      const stop = Trial.end_slot[0] ?? 0;
      indices.fill(-1);
      for (let k = 0; k < stop; k++) {
        const role = Beams.kind[k];
        if (!role) continue;
        if (role > 4 || (role === 1 && road !== members - start)) {
          throw Error("Invalid stock or out-of-order road panel in graph " + i);
        }
        const a = Beams.a[k] ?? -1, b = Beams.b[k] ?? -1;
        if (indices[a] === -1) indices[a] = joints++ - first;
        if (indices[b] === -1) indices[b] = joints++ - first;
        const from = indices[a] ?? -1, to = indices[b] ?? -1;
        if (from < 0 || to < 0) throw Error("Member references a missing node");
        // Preserve both floats exactly. Reconstructing rest lengths with
        // GPU sqrt changes failure timing near the buckling threshold.
        keys[members] = from | to << 7 | (role - 1) << 14;
        values[2 * members] = Beams.rest[k] ?? 0;
        values[2 * members + 1] = Beams.gauge[k] ?? 0;
        members++;
        if (role === 1) road++;
      }
      for (let n = 0; n < indices.length; n++) {
        const row = indices[n] ?? -1;
        if (row < 0) continue;
        const m = (first + row) * 3;
        nodes[m] = Joints.x[n] ?? 0;
        nodes[m + 1] = Joints.y[n] ?? 0;
        nodes[m + 2] = Joints.inv_mass[n] ?? 0;
      }
      const count = members - start;
      if (count !== Trial.members[0] || joints - first > indices.length || count > Links.capacity / capacity) {
        throw Error("Invalid candidate graph " + i);
      }
      heads[i * 4] = first;
      heads[i * 4 + 1] = start;
      heads[i * 4 + 2] = count | road << 8 | (Trial.route[0] ? 8192 : 0);
      heads[i * 4 + 3] = Trial.cost[0] ?? 0;
    }
  }

  function upload(queue: GPUQueue, uniform: GPUBuffer, plans: GPUBuffer, sample = -1) {
    site[16] = joints;
    site[17] = members;
    site[18] = 12 * sample;
    site[19] = width;
    queue.writeBuffer(uniform, 0, site);
    queue.writeBuffer(plans, shape.relOffset, data, shape.relOffset, width * 16);
    if (joints) queue.writeBuffer(plans, point.relOffset, data, point.relOffset, 12 * joints);
    const keyBytes = 4 * Math.ceil(members / 2);
    if (members % 2) keys[members] = 0;
    if (members) {
      queue.writeBuffer(plans, edge.relOffset, data, edge.relOffset, 8 * members);
      queue.writeBuffer(plans, packed_ends.relOffset, data, packed_ends.relOffset, keyBytes);
    }
    return width * 16 + 12 * joints + 8 * members + keyBytes + site.byteLength;
  }
  function decode(program: HullProgram, records: Float32Array) {
    const { scores } = program.tables.Brain;
    const stride = records.length / width;
    if (stride !== 2 && stride !== 4) throw Error("Invalid trial result size");
    for (let i = 0; i < width; i++) {
      const flags = Number(records[stride * (i + 1) - 1]);
      const drive = flags & 7;
      const pieces = Number(heads[i * 4 + 2]) & 255;
      if (drive < 2 || drive > 5 || !Number.isInteger(flags) || (flags >> 4 & 255) !== pieces) {
        throw Error("Incomplete or mismatched trial " + i);
      }
      if (stride === 2) {
        scores[i * 4] = Number(records[i * 2]);
        scores[i * 4 + 1] = Number(heads[i * 4 + 3]);
        scores[i * 4 + 3] = flags;
      }
    }
    if (stride === 2) program.actions.score_outcomes(width);
    else scores.set(records);
  }

  return {
    prepare, upload, site, width, decode,
    get joints() { return joints; },
    get members() { return members; },
    row(id: number, offset: number) {
      const joint = Number(heads[id * 4]) + offset;
      const end = id + 1 < width ? Number(heads[(id + 1) * 4]) : joints;
      if (joint >= end) throw Error("Sample outside graph " + id);
      return joint;
    },
  };
}

export type Pack = ReturnType<typeof createPack>;
