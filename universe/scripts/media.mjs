// The four stills and the accelerated flight use the same camera and graph.
import assert from "node:assert/strict";
import { execFileSync, spawn } from "node:child_process";
import { once } from "node:events";
import { statSync } from "node:fs";
import { join } from "node:path";
import { pipeline } from "node:stream/promises";
import { root, out } from "./load-engine.mjs";

export async function media(shots, resize, seek, pixels) {
  const [surface, ascent, orbit, warp] = shots.map(({ name }) => join(out, name + ".png"));
  const hero = join(root, "../assets/universe-hero.jpg");
  const strip = join(root, "../assets/universe-strip.jpg");
  const og = join(root, "public/og.png");
  const movie = join(out, "tour.mkv");
  const gif = join(root, "../assets/universe-demo.gif");
  const log = ["-y", "-loglevel", "error"];
  const still = ["-frames:v", "1", "-q:v", "3", "-pix_fmt", "yuvj420p"];
  execFileSync("ffmpeg", [...log, "-i", surface, ...still, hero]);
  execFileSync("ffmpeg", [...log, "-i", surface, "-vf", "scale=1200:675:flags=lanczos,crop=1200:630",
    "-frames:v", "1", og]);
  execFileSync("ffmpeg", [
    ...log, "-i", surface, "-i", ascent, "-i", orbit, "-i", warp,
    "-filter_complex", "hstack=inputs=4,scale=1920:270:flags=lanczos", ...still, strip,
  ]);

  const w = 960, h = 540;
  resize(w, h);
  // Each pair maps a frame number to a point on the tour in seconds. The
  // camera stays in flight during the entire shot, even between GIF frames.
  const marks = [[0, 0], [15, 15.5], [34, 24.5], [44, 31.5], [64, 39.1], [75, 45.7], [93, 48.2]];
  async function* frames() {
    for (let i = 1; i < marks.length; i++) {
      const [start, t] = marks[i - 1];
      const [end, next] = marks[i];
      for (let k = start; k < end; k++) {
        await seek({ at: t + (next - t) * (k - start) / (end - start) });
        yield await pixels();
      }
    }
    await seek({ at: marks.at(-1)[1] });
    yield await pixels();
  }
  const encoder = spawn("ffmpeg", [
    ...log, "-f", "rawvideo", "-pix_fmt", "rgba", "-s", w + "x" + h, "-r", "20",
    "-i", "pipe:0", "-c:v", "ffv1", "-pix_fmt", "bgr0", movie,
  ], { stdio: ["pipe", "ignore", "inherit"] });
  const [[code]] = await Promise.all([once(encoder, "close"), pipeline(frames(), encoder.stdin)]);
  assert.equal(code, 0, "ffmpeg could not encode the flight");
  execFileSync("ffmpeg", [
    ...log, "-i", movie, "-filter_complex",
    "scale=400:225:flags=lanczos,split[run][rgb];[rgb]palettegen=stats_mode=single:max_colors=96[pal];" +
      "[run][pal]paletteuse=new=1:dither=bayer:bayer_scale=5",
    "-loop", "0", gif,
  ]);
  for (const file of [hero, strip, gif, og]) console.log(file, statSync(file).size, "bytes");
}
