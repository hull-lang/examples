import { solids } from "./solids";
import { createAssetCatalog, defineAsset } from "@hull-lang/engine/core/assets/catalog";
import { cookAssets } from "@hull-lang/engine/core/assets/cook";
import { parseGlbScene } from "@hull-lang/engine/core/mesh/glb_scene";
import type { GlbMaterial } from "@hull-lang/engine/core/mesh/glb_materials";

export const models = ["rover", "dumper", "titan", "cliff_abutment", "anchor_pin", "river_pillar"] as const;
export type Model = typeof models[number];

export async function loadModels(read: (id: Model) => Promise<Uint8Array>) {
  const materials = new Map<string, GlbMaterial>();
  const sources = await Promise.all(models.map(async (id) =>
    defineAsset({ id, source: { kind: "glb", bytes: await read(id), adapter } }),
  ));
  function adapter(bytes: Uint8Array, name: string) {
    const scene = parseGlbScene(bytes);
    // HullYeah uses unsuffixed base names plus *_LOD1. Grouping only suffixed
    // nodes would append a second copy of every part to the base geometry.
    const parts = scene.submeshes.filter((part) => part.lodLevel === 0);
    const count = parts.reduce((sum, part) => sum + part.vertexCount, 0);
    const positions = new Float32Array(count * 4);
    const normals = new Float32Array(count * 4);
    const uvsColors = new Float32Array(count * 4);
    const rgba = new Uint32Array(uvsColors.buffer);
    const indices = new Uint32Array(parts.reduce((sum, part) => sum + part.indexCount, 0));
    let vertex = 0, index = 0;
    for (const part of parts) {
      const mat = scene.materials[part.materialIndex];
      if (!mat) throw Error("Missing material on " + part.name);
      materials.set(mat.name, mat);
      positions.set(part.positions, vertex * 4);
      normals.set(part.normals, vertex * 4);
      uvsColors.set(part.uvsColors, vertex * 4);
      // Sculta writes linear glTF factors. The engine studio expects packed sRGB bytes.
      const [r, g, b] = mat.baseColorFactor;
      const color = 0xfe000000 | srgb(r) | (srgb(g) << 8) | (srgb(b) << 16);
      for (let i = 0; i < part.vertexCount; i++) rgba[(vertex + i) * 4 + 2] = color;
      for (const local of part.indices) indices[index++] = vertex + local;
      vertex += part.vertexCount;
    }
    const slots = scene.materials.map((mat) => mat.name);
    return {
      mesh: { name, positions, normals, uvsColors, indices },
      materials: slots, materialSlots: slots,
    };
  }
  const catalog = createAssetCatalog(sources);
  const cooked = cookAssets([...catalog.list(), ...solids()], { maxVertices: 12000, maxTriangles: 6000, maxBoundsExtent: 20 });
  return { catalog, cooked, materials };
}

function srgb(channel: number): number {
  return Math.round(255 * Math.pow(Math.max(0, Math.min(1, channel)), 1 / 2.2));
}

export type Shape = Model | ReturnType<typeof solids>[number]["id"];
export type Models = Awaited<ReturnType<typeof loadModels>>;
