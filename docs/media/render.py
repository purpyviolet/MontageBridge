"""Regenerate the README animations from participant-averaged summaries."""
from decimal import Decimal, ROUND_HALF_UP
from functools import lru_cache
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
import posterior


HERE = Path(__file__).resolve().parent
S = 2
WIDTH, HEIGHT = 1120, 438
BG, INK, MUTED, GRID = "#f7fafc", "#142c47", "#51667b", "#d9e4ec"
BLUE, CORAL = "#1461bc", "#c94a32"


@lru_cache(None)
def font(size, bold):
    for path in (("segoeuib.ttf", "DejaVuSans-Bold.ttf", "Arial Bold.ttf") if bold
                 else ("segoeui.ttf", "DejaVuSans.ttf", "Arial.ttf")):
        try:
            return ImageFont.truetype(path, size * S)
        except OSError:
            continue
    return ImageFont.load_default(size=size * S)


class Canvas:
    def __init__(self, title, keys):
        self.image = Image.new("RGB", (WIDTH*S, HEIGHT*S), BG)
        self.draw = ImageDraw.Draw(self.image)
        self.text(32, 36, title, 26, bold=True)
        for x, label, color in zip((642, 826), keys, (BLUE, CORAL)):
            self.line([(x, 37), (x+29, 37)], color, 3)
            self.dot(x+14, 37, 4, color)
            self.text(x+39, 36, label, 18, color, True)
        self.line([(32, 72), (1088, 72)], GRID)
        self.line([(560, 96), (560, 412)], GRID)

    def text(self, x, y, label, size=16, color=INK, bold=False, anchor="lm"):
        self.draw.text((x*S, y*S), str(label), font=font(size, bold), fill=color, anchor=anchor)

    def line(self, points, color, width=1):
        self.draw.line([(round(x*S), round(y*S)) for x, y in points],
                       fill=color, width=round(width*S), joint="curve")

    def dot(self, x, y, r, color):
        self.draw.ellipse(tuple(round(t*S) for t in (x-r, y-r, x+r, y+r)), fill=color)

    def panel(self, side, group):
        start = 32 + side*552
        src, dst = group["source"], group["target"]
        self.text(start, 108, f"{src}  \u2192  {dst}", 21, bold=True)
        self.text(start+502, 108, f"{group['participants']} participants", 16, MUTED, anchor="rm")
        return start+44, start+492

    def finish(self):
        return self.image.resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)


def marker(c, point, color):
    c.dot(*point, 7, BG)
    c.dot(*point, 5, color)


def response(data, index):
    c = Canvas("Mean EEG response at Oz", ("Before BWC", "After BWC"))
    time = 1000 / data["sample_rate_hz"]
    for side, group in enumerate(data["groups"]):
        left, right = c.panel(side, group)
        x = lambda t: left + (right-left)*t/700
        y = lambda u: 259 - (78 if side == 0 else 29)*u
        c.text(left-44, 146, "Model units", 16, MUTED)
        c.text(right, 146, f"{index*time:.0f} ms", 17, INK, True, "rm")
        for tick in ((-1, 0, 1) if side == 0 else (-3, 0, 3)):
            c.text(left-12, y(tick), tick, 16, MUTED, anchor="rm")
            c.line([(left, y(tick)), (right, y(tick))], GRID if tick else "#b3c5d5")
        for t in range(0, 701, 100):
            c.text(x(t), 379, t, 16, MUTED, anchor="mm")
        c.text((left+right)/2, 411, "Time after stimulus onset (ms)", 16, MUTED, anchor="mm")
        c.line([(x(index*time), 161), (x(index*time), 362)], MUTED, 1.5)
        for signals, color in zip(group["posterior_mean"], (BLUE, CORAL)):
            values = signals[data["axes"].index("Oz")]
            points = [(x(i*time), y(a)) for i, a in enumerate(values)]
            c.line(points, color, 3)
            marker(c, points[index], color)
    return c.finish()


def retrieval(data, k):
    c = Canvas("Top-k retrieval accuracy", ("STAGE", "MontageBridge + STAGE"))
    for side, group in enumerate(data["groups"]):
        left, right = c.panel(side, group)
        count = group["participants"] * group["queries_per_person"]
        x = lambda rank: left + (right-left)*(rank-1)/19
        y = lambda hits: 351 - 183*hits/(count*.9)
        for tick in (0, 30, 60, 90):
            height = y(count*tick/100)
            c.text(left-10, height, f"{tick}%", 15, MUTED, anchor="rm")
            c.line([(left, height), (right, height)], GRID)
        for rank in (1, 5, 10, 15, 20):
            c.text(x(rank), 375, rank, 16, MUTED, anchor="mm")
        c.text((left+right)/2, 410, "Number of candidates retained (k)", 16, MUTED, anchor="mm")
        c.text(left-44, 143, f"Top-{k}", 18, bold=True)
        c.line([(x(k), 168), (x(k), 351)], "#95adc3", 1.5)
        for j, (values, color, light) in enumerate(zip(group["top_k_hits"], (BLUE, CORAL),
                                                       ("#98b6db", "#edb29f"))):
            points = [(x(i+1), y(hits)) for i, hits in enumerate(values)]
            c.line(points, light, 2.5)
            c.line(points[:k], color, 3)
            for point in points[:k-1]:
                c.dot(*point, 2.5, color)
            marker(c, points[k-1], color)
            percent = Decimal(100 * values[k-1]) / count
            display = percent.quantize(Decimal(".01"), rounding=ROUND_HALF_UP)
            c.text(right-115*(1-j), 143, f"{display}%", 21, color, True, "rm")
    return c.finish()


def save(name, frames, delays):
    frames = list(frames)
    palette = frames[0].quantize(192)
    indexed = [im.quantize(palette=palette, dither=Image.Dither.NONE) for im in frames]
    indexed[0].save(HERE / name, save_all=True, append_images=indexed[1:], duration=delays,
                    loop=0, disposal=1, optimize=False)


if __name__ == "__main__":
    data = json.loads((HERE / "cohorts.json").read_text(encoding="utf-8"))
    posterior.render(data)
    indices = list(range(0, 175, 2))
    save("waveforms.gif", (response(data, i) for i in indices), [80]*87+[850])
    ranks = range(1, 21)
    save("retrieval.gif", (retrieval(data, k) for k in ranks),
         [1500 if k in (1, 5) else 950 if k == 20 else 230 for k in ranks])
