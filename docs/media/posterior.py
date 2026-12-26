"""Build a synchronized 175-sample view of both posterior response fields."""
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import ConvexHull

OUT = Path(__file__).resolve().parent
INK, SLATE, GRID = "#172c45", "#52687c", "#d4dfe6"
BLUE, GREEN = "#2165b9", "#00856e"
COLORS = np.array([list(bytes.fromhex(c)) for c in (
    "11295c", "2258a1", "569ad2", "b0d9ee", "fafafa",
    "ffdfb5", "f58b5a", "cd383c", "73142c")])

W, H = 1180, 782
MW, MH = 334, 137
MAP_STARTS = (40, 423, 806)
BASELINES = (354, 666)
XS = np.linspace(86, 1130, 175)
LEVELS = 128
LIMIT = np.arcsinh(4.5/.10)


def colormap(count):
    grid = np.linspace(0, len(COLORS)-1, count)
    return np.column_stack([np.interp(grid, np.arange(len(c)), c)
                            for c in COLORS.T]).round().astype("uint8")


@lru_cache(maxsize=16)
def face(size, bold=False):
    for font in (("timesbd.ttf", "LiberationSerif-Bold.ttf", "DejaVuSerif-Bold.ttf") if bold
                 else ("times.ttf", "LiberationSerif-Regular.ttf", "DejaVuSerif.ttf")):
        try:
            return ImageFont.truetype(font, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def setup(groups, loc):
    canvas = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(canvas)

    def text(x, y, label, size, color=INK, bold=False, align="mm"):
        d.text((x, y), label, font=face(size, bold), fill=color, anchor=align)

    text(33, 33, "MontageBridge", 34, INK, True, "lm")
    text(33, 69, "Posterior EEG responses on the model time grid", 21, SLATE, False, "lm")
    text(1142, 69, "Model time", 19, SLATE, False, "rm")
    d.ellipse((685, 16, 745, 76), fill="#f1f5f8", outline=SLATE, width=2)
    d.line([(709, 16), (715, 9), (721, 16)], SLATE, 2)
    points = [(round(715+30*x), round(46-30*y)) for x,y in loc]
    d.polygon([points[j] for j in ConvexHull(loc).vertices], fill="#accddd", outline=INK)
    for x, y in points:
        d.ellipse((x-1,y-1,x+1,y+1), fill=INK)
    text(760, 33, "Posterior coverage", 19, INK, True, "lm")
    text(760, 60, "17 electrodes", 18, SLATE, False, "lm")
    d.line((33, 93, 1147, 93), INK, 2)
    for x, label, c in zip(MAP_STARTS, ("Input", "After BWC", "Input minus corrected"),
                           (BLUE, GREEN, INK)):
        text(x+MW/2, 116, label, 23, c, True)
    signals = []
    for i, z in enumerate(groups):
        baseline = BASELINES[i]
        if i:
            d.line((33, 434, 1147, 434), GRID, 2)
        text(35, baseline-198, f"{z['source']}  \u2192  {z['target']}", 23, INK, True, "lm")
        text(1145, baseline-198, f"{z['participants']} participants", 19, SLATE, False, "rm")
        avg = np.asarray(z["posterior_mean"])
        signals.append(np.stack([avg[0], avg[1], avg[0]-avg[1]]))
        text(30, baseline, "Oz", 21, INK, True)
        for tick in (-3, 0, 3):
            text(74, baseline-12*tick, str(tick).replace("-", "\u2212"), 15, SLATE, False, "rm")
        d.line((86, baseline, 1130, baseline), GRID, 1)
        for ms in range(0, 700, 100):
            x = int(XS[ms//4])
            d.line((x, baseline-43, x, baseline+43), GRID)
            text(x, baseline+57, str(ms), 16, SLATE)
        text(1130, baseline+57, "696 ms", 16, SLATE)
        layer = Image.new("RGBA", (W*3, 96*3))
        for k, color in enumerate([BLUE, GREEN]):
            ImageDraw.Draw(layer).line(list(zip(3*XS, 144-avg[k,15]*36)), fill=color,
                                       width=8, joint="curve")
        layer = layer.resize((W, 96), Image.Resampling.LANCZOS)
        canvas.paste(layer, (0, baseline-48), layer)
    d.line((33, 743, 1147, 743), GRID)
    text(33, 762, "Cohort means   /   200 stimuli per participant", 18, SLATE, False, "lm")
    text(815, 762, "Normalized units   (asinh)", 17, SLATE, False, "rm")
    for x, label in [(842, "\u22124.5"), (992, "0"), (1140, "+4.5")]:
        text(x, 762, label, 17, INK)
    for x, rgb in enumerate(colormap(253), 866):
        if abs(x-992)>10:
            d.line((x, 756, x, 768), tuple(rgb))
    return canvas, np.stack(signals)


def render(data):
    assert data["sample_rate_hz"] == 250 and data["axes"][15] == "Oz"
    assert data["order"] == ["without_bwc", "with_bwc"]
    loc = np.asarray(data["xy"])
    background, signals = setup(data["groups"], loc)
    assert signals.shape == (2, 3, 17, 175) and abs(signals).max() < 4.5
    gx, gy = np.meshgrid(np.linspace(-.72, .72, MW), np.linspace(-.44, -1.03, MH))
    weights = LinearNDInterpolator(loc, np.eye(17))(gx, gy)
    inside = np.isfinite(weights[..., 0])
    weights = np.nan_to_num(weights).astype("float32")
    np.testing.assert_allclose(weights[inside].sum(1), 1, atol=1e-6)
    xy = [(round((x+.72)*(MW-1)/1.44), round((-.44-y)*(MH-1)/.59)) for x,y in loc]
    # Reserve half the GIF palette for the shared diverging scale to prevent flicker.
    palette = background.quantize(colors=124)
    markers = list(bytes.fromhex("".join(c[1:] for c in (INK, BLUE, GREEN, "#ffffff"))))
    lut = colormap(LEVELS)
    palette.putpalette(palette.getpalette()[:372]+markers+lut.ravel().tolist())
    base = background.quantize(palette=palette, dither=Image.Dither.NONE)
    mask = Image.fromarray(inside)
    stroke = Image.new("RGBA", (MW, MH))
    pen = ImageDraw.Draw(stroke)
    boundary = [xy[j] for j in ConvexHull(loc).vertices]
    pen.line(boundary+boundary[:1], INK, 1)
    for j,(x,y) in enumerate(xy):
        r = 5 if j==15 else 3
        pen.ellipse((x-r, y-r, x+r, y+r), fill=INK, outline="white", width=2 if j==15 else 1)
    overlay = stroke.convert("RGB").quantize(palette=palette, dither=Image.Dither.NONE)
    frames = []
    for t in range(175):
        values = np.einsum("hwc,ijc->ijhw", weights, signals[..., t])
        maps = np.rint((np.arcsinh(values/.10)/LIMIT+1)*63.5).astype("uint8")+128
        frame = base.copy()
        art = ImageDraw.Draw(frame)
        art.text((1142, 32), f"{t*4} ms", font=face(35, True), anchor="rm", fill=INK)
        for i, baseline in enumerate(BASELINES):
            for x, field in zip(MAP_STARTS, maps[i]):
                pos = (x, baseline-177)
                layer = Image.fromarray(field).convert("P")
                layer.putpalette(palette.getpalette())
                frame.paste(layer, pos, mask)
                frame.paste(overlay, pos, stroke.getchannel("A"))
            x = round(XS[t])
            art.line((x, baseline-44, x, baseline+44), INK, 2)
            for j, color in enumerate([BLUE, GREEN]):
                y = round(baseline-signals[i,j,15,t]*12)
                art.ellipse((x-6,y-6,x+6,y+6), fill=color, outline="white", width=2)
        frames.append(frame)
    path = OUT/"posterior_time.gif"
    frames[0].save(path, save_all=True, append_images=frames[1:], loop=0, duration=60,
                   disposal=1, optimize=False, palette=palette.getpalette())
    with Image.open(path) as check:
        assert check.n_frames==175
        check.seek(174)
        check.load()
    print(path, path.stat().st_size)
