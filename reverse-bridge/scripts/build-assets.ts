import { loadModels, models } from "../src/assets/meshes";
import { mkdir, readdir } from "node:fs/promises";
import { parseGlbScene } from "@hull-lang/engine/core/mesh/glb_scene";

await mkdir(".hull", { recursive: true });
await mkdir("public/assets", { recursive: true });

const files = (await readdir("assets/sculta")).filter((f) => f.endsWith(".sculta")).sort();
for (const id of models) {
  if (!files.includes(id + ".sculta")) throw Error("Missing scene " + id);
}
for (const file of files) {
  const id = file.slice(0, -7);
  const raw = `.hull/${id}.glb`;
  const glb = `public/assets/${id}.glb`;
  const sculpt = Bun.spawnSync([
    "npx", "-y", "sculta-3d@0.4.7", "eval", "--scene", "--out", raw, "assets/sculta/" + file,
  ]);
  if (!sculpt.success) throw Error(file + "\n" + sculpt.stdout + sculpt.stderr);
  const condition = Bun.spawnSync(
    ["npx", "-y", "hullyeah-3d@0.4.0", "eval", "--load", raw, "--out", glb],
    { stdin: Buffer.from(
      "model = asset | weld(eps=0.00001,preserve_parts=true) | fix_normals() | uv_pack() | lod(0.48)\n",
    ) },
  );
  if (!condition.success) throw Error(file + "\n" + condition.stdout + condition.stderr);
  const scene = parseGlbScene(await Bun.file(glb).bytes());
  const base = scene.submeshes.filter((part) => part.lodLevel === 0);
  if (!base.length || !scene.submeshes.some((part) => part.lodLevel === 1)
    || scene.submeshes.some((part) => !part.positions.every(Number.isFinite)
      || !part.normals.every(Number.isFinite) || !part.indexCount
      || !scene.materials[part.materialIndex])) throw Error("Invalid export " + id);
  for (const part of scene.submeshes) {
    for (let i = 0; i < part.normals.length; i += 4) {
      const length = Math.hypot(...part.normals.subarray(i, i + 3));
      if (Math.abs(length - 1) > 0.01) throw Error(id + " bad normal on " + part.name);
    }
  }
  console.log(id, base.length, "parts", base.reduce((n, part) => n + part.indexCount / 3, 0), "triangles");
}
const { cooked, catalog, materials } = await loadModels((id) => Bun.file(`public/assets/${id}.glb`).bytes());
if (!materials.get("signal")?.emissiveFactor.some((channel) => channel > 0)
  || !catalog.get("river_pillar").materials.includes("pier_bearing")
  || !catalog.get("rover").materials.includes("wheel_tread")
  || !catalog.get("dumper").materials.includes("wheel_dumper_rubber")
  || !catalog.get("titan").materials.includes("wheel_titan_rubber")
  || !catalog.get("cliff_abutment").materials.includes("pad")) throw Error("Missing material");
console.log("MegaBuf", cooked.megaBuf.manifest.totalVertices, "vertices");
