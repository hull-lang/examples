import { mkdir, readFile, writeFile } from "node:fs/promises";
import { renderAssetSheet } from "@hull-lang/engine/core/assets/turntable";
import { encodeRgbaPng } from "@hull-lang/engine/core/assets/png";
import { installCoreGpuLeakGuard } from "@hull-lang/engine/core/render/graph";
import { loadModels } from "../src/assets/meshes";

export async function run(device: GPUDevice) {
  const { catalog } = await loadModels((id) => readFile(`public/assets/${id}.glb`));
  await mkdir(".vqa", { recursive: true });
  const guard = installCoreGpuLeakGuard(device);
  try {
    for (const entry of catalog.list()) {
      const sheet = await renderAssetSheet(device, entry, {
        tileWidth: 384, tileHeight: 320, columns: 2, msaaCount: 4, showFloor: true,
      });
      if (sheet.tiles.some((tile) => tile.coverage.touchesBorder || !tile.coverage.foregroundPixels)) {
        throw Error("Bad framing for " + entry.id);
      }
      await writeFile(`.vqa/${entry.id}.png`, encodeRgbaPng(sheet.rgba, sheet.width, sheet.height));
      console.log(entry.id, sheet.tiles.map((tile) => tile.coverage.foregroundPixels));
    }
    const stats = guard.getStats();
    console.log(stats);
    if (stats.liveBuffers || stats.liveTextures || stats.msaaStoreViolations) {
      throw Error("Studio resource leak");
    }
  } finally {
    guard.dispose();
  }
}
