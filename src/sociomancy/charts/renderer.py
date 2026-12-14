"""Headless browser renderer exporting dark-framed PNG, MP4, and Godot-ready OGV."""

from __future__ import annotations

import asyncio
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Sequence

from jinja2 import Environment, FileSystemLoader
from PIL import Image, ImageChops
from pyppeteer import launch

CHARTS_PKG_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = CHARTS_PKG_DIR / "templates"
THEME_PATH = CHARTS_PKG_DIR / "chart-theme.json"

DEFAULT_DURATION = 3.0
DEFAULT_FPS = 25
VIEWPORT_WIDTH = 1600
VIEWPORT_HEIGHT = 1200


# Installed before the page loads when a video is captured: the page's clock
# (Date, performance.now, requestAnimationFrame) only moves when the renderer
# advances it, one frame at a time. Screenshots can take as long as they like
# and the animation is still recorded at its real speed.
VIRTUAL_CLOCK_JS = """() => {
  const RealDate = Date;
  const start = RealDate.now();
  let now = start;
  const perfStart = performance.now();
  let queue = [];
  let nextId = 0;
  function VirtualDate(...args) {
    if (!(this instanceof VirtualDate)) return new RealDate(now).toString();
    return args.length ? new RealDate(...args) : new RealDate(now);
  }
  VirtualDate.prototype = RealDate.prototype;
  VirtualDate.now = () => now;
  VirtualDate.parse = RealDate.parse;
  VirtualDate.UTC = RealDate.UTC;
  window.Date = VirtualDate;
  performance.now = () => perfStart + (now - start);
  window.requestAnimationFrame = (cb) => { queue.push([++nextId, cb]); return nextId; };
  window.cancelAnimationFrame = (id) => { queue = queue.filter((item) => item[0] !== id); };
  window.__advanceClock = (ms) => {
    now += ms;
    const due = queue;
    queue = [];
    for (const [, cb] of due) {
      try { cb(performance.now()); } catch (err) { console.error(err); }
    }
  };
}"""


def load_theme() -> str:
    if THEME_PATH.exists():
        return THEME_PATH.read_text(encoding="utf-8")
    return "{}"


def autocrop_frame(im: Image.Image, *, even_dimensions: bool = False) -> Image.Image:
    """Crop uniform outer background while preserving the dark chart card frame."""
    bg = Image.new(im.mode, im.size, im.getpixel((0, 0)))
    diff = ImageChops.difference(im, bg)
    bbox = diff.getbbox()
    cropped = im.crop(bbox) if bbox else im
    if even_dimensions:
        w, h = cropped.size
        even_w = w - (w % 2)
        even_h = h - (h % 2)
        if even_w != w or even_h != h:
            cropped = cropped.crop((0, 0, max(even_w, 2), max(even_h, 2)))
    return cropped


def _encode_with_ffmpeg(frames_pattern: Path, output_path: Path, fmt: str, fps: int) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError(
            f"ffmpeg is required to export .{fmt} files. Install ffmpeg or export png only."
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "mp4":
        cmd = [
            ffmpeg,
            "-y",
            "-framerate",
            str(fps),
            "-i",
            str(frames_pattern),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-b:v",
            "15000k",
            "-preset",
            "medium",
            "-an",
            str(output_path),
        ]
    elif fmt == "ogv":
        # Godot VideoStreamTheora compatible Ogg/Theora encoding
        cmd = [
            ffmpeg,
            "-y",
            "-framerate",
            str(fps),
            "-i",
            str(frames_pattern),
            "-c:v",
            "libtheora",
            "-q:v",
            "8",
            "-pix_fmt",
            "yuv420p",
            "-an",
            str(output_path),
        ]
    else:
        raise ValueError(f"Unsupported video format: {fmt}")

    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed for {output_path}:\n{proc.stderr[-800:]}")


class ChartRenderer:
    """Batch-friendly chart renderer using a single shared headless browser session."""

    def __init__(
        self,
        *,
        fps: int = DEFAULT_FPS,
        width: int = VIEWPORT_WIDTH,
        height: int = VIEWPORT_HEIGHT,
    ):
        self.fps = fps
        self.width = width
        self.height = height
        self._env = Environment(loader=FileSystemLoader(TEMPLATES_DIR))
        self._theme_json = load_theme()

    def _render_html(self, template_name: str, context: dict[str, Any], out_html: Path) -> None:
        template = self._env.get_template(template_name)
        ctx = dict(context)
        ctx.setdefault("theme_json", self._theme_json)
        out_html.write_text(template.render(**ctx), encoding="utf-8")

    async def _render_one(
        self,
        browser,
        *,
        template_name: str,
        context: dict[str, Any],
        output_stem: Path,
        formats: Sequence[str],
        duration: float,
        width: int | None = None,
        height: int | None = None,
        autocrop: bool = True,
    ) -> list[Path]:
        fmt_set = {f.lower().lstrip(".") for f in formats}
        want_png = "png" in fmt_set
        video_fmts = [f for f in ("mp4", "ogv") if f in fmt_set]
        written: list[Path] = []

        with tempfile.TemporaryDirectory(prefix="sociomancy_chart_") as tmp:
            tmp_dir = Path(tmp)
            html_path = tmp_dir / "chart.html"
            self._render_html(template_name, context, html_path)

            page = await browser.newPage()
            if video_fmts:
                await page.evaluateOnNewDocument(VIRTUAL_CLOCK_JS)
            await page.setViewport({"width": width or self.width, "height": height or self.height})
            # A frameless (full-page) chart keeps the exact page size; the report card is cropped to its frame.
            crop = autocrop_frame if autocrop else (lambda im, even_dimensions=False: im)
            await page.goto(f"file://{html_path.resolve()}")

            # Wait until the page has drawn the chart (after its custom font, if any).
            try:
                await page.waitForFunction(
                    "() => window.__chartReady !== false", {"timeout": 15000, "polling": 50}
                )
            except Exception:  # noqa: BLE001 - older templates have no flag; carry on as before
                pass

            driven = await page.evaluate("() => typeof window.renderWordFrame === 'function'")

            if video_fmts:
                total_frames = max(int(duration * self.fps), 2)
                frame_ms = 1000.0 / self.fps
                for i in range(total_frames):
                    if driven:
                        await page.evaluate("(t) => window.renderWordFrame(t)", i / (total_frames - 1))
                    else:
                        # Frame 0 is the first drawn frame; each later one is 1/fps later.
                        await page.evaluate("(ms) => window.__advanceClock(ms)", 0 if i == 0 else frame_ms)
                    raw_path = tmp_dir / f"raw_{i:04d}.png"
                    await page.screenshot({"path": str(raw_path)})
                    img = Image.open(raw_path)
                    cropped = crop(img, even_dimensions=True)
                    cropped.save(tmp_dir / f"frame_{i:04d}.png")

                # If PNG is also requested, reuse the final frame!
                if want_png:
                    png_out = output_stem.with_suffix(".png")
                    png_out.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(tmp_dir / f"frame_{total_frames - 1:04d}.png", png_out)
                    written.append(png_out)
                    want_png = False

                pattern = tmp_dir / "frame_%04d.png"
                for vfmt in video_fmts:
                    v_out = output_stem.with_suffix(f".{vfmt}")
                    _encode_with_ffmpeg(pattern, v_out, vfmt, self.fps)
                    written.append(v_out)

            if want_png:
                if driven:
                    await page.evaluate("() => window.renderWordFrame(1)")
                else:
                    await asyncio.sleep(duration + 0.5)
                raw_path = tmp_dir / "final.png"
                await page.screenshot({"path": str(raw_path)})
                img = Image.open(raw_path)
                cropped = crop(img, even_dimensions=False)
                png_out = output_stem.with_suffix(".png")
                png_out.parent.mkdir(parents=True, exist_ok=True)
                cropped.save(png_out)
                written.append(png_out)

            await page.close()

        return written

    async def _render_batch_async(self, jobs: Sequence[dict[str, Any]]) -> list[Path]:
        browser = await launch(headless=True, args=["--no-sandbox"])
        written: list[Path] = []
        try:
            for job in jobs:
                stem: Path = job["output_stem"]
                fmts: Sequence[str] = job["formats"]
                print(f"[render] {stem.name} -> {', '.join(fmts)}")
                paths = await self._render_one(
                    browser,
                    template_name=job["template"],
                    context=job["context"],
                    output_stem=stem,
                    formats=fmts,
                    duration=float(job.get("duration", DEFAULT_DURATION)),
                    width=job.get("width"),
                    height=job.get("height"),
                    autocrop=bool(job.get("autocrop", True)),
                )
                written.extend(paths)
                for p in paths:
                    print(f"  [+] {p}")
        finally:
            await browser.close()
        return written

    def render_batch(self, jobs: Sequence[dict[str, Any]]) -> list[Path]:
        if not jobs:
            return []
        return asyncio.run(self._render_batch_async(jobs))
