import numpy as np, skia, subprocess, math
from PIL import Image, ImageDraw, ImageFilter

FD = "/tmp/claude-0/s/814671669669/scratchpad/fonts/"
_tf = {}
def tf(name):
    if name not in _tf:
        _tf[name] = skia.Typeface.MakeFromFile(FD + name)
    return _tf[name]
def font(name, size):
    f = skia.Font(tf(name), size); f.setSubpixel(True); f.setEdging(skia.Font.Edging.kAntiAlias); return f

def fbm(w, h, octaves=6, seed=0, base=4, persistence=0.55, sx=1.0, sy=1.0):
    rng = np.random.default_rng(seed)
    out = np.zeros((h, w), np.float32); amp = 1.0; tot = 0
    for o in range(octaves):
        gw = max(2, int(base * (2 ** o) * sx)); gh = max(2, int(base * (2 ** o) * sy))
        g = rng.random((gh, gw)).astype(np.float32)
        im = Image.fromarray(g, mode="F").resize((w, h), Image.BICUBIC)
        out += amp * np.asarray(im); tot += amp; amp *= persistence
    out /= tot
    out = (out - out.min()) / (out.max() - out.min() + 1e-9)
    return out

def fbm1d(n, octaves=6, seed=0, base=3, persistence=0.5):
    return fbm(n, 2, octaves, seed, base, persistence, 1.0, 0.0001)[0]

def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)

def ease(t):
    t = max(0.0, min(1.0, t)); return t * t * (3 - 2 * t)

def poly_mask(w, h, pts, blur=1.0):
    m = Image.new("L", (w, h), 0); ImageDraw.Draw(m).polygon([tuple(p) for p in pts], fill=255)
    if blur: m = m.filter(ImageFilter.GaussianBlur(blur))
    return np.asarray(m).astype(np.float32) / 255.0

def to_skimage(rgb, alpha=None):
    rgb = np.clip(rgb, 0, 1)
    h, w = rgb.shape[:2]
    a = np.ones((h, w), np.float32) if alpha is None else np.clip(alpha, 0, 1)
    arr = np.dstack([rgb * a[..., None], a])  # premultiplied
    arr = (arr * 255 + 0.5).astype(np.uint8)
    return skia.Image.fromarray(np.ascontiguousarray(arr), colorType=skia.kRGBA_8888_ColorType, alphaType=skia.kPremul_AlphaType)

def C(r, g, b, a=1.0):
    return skia.Color4f(float(r), float(g), float(b), float(a))

def paint(col, stroke=None, blur=None, cap=True):
    p = skia.Paint(AntiAlias=True)
    p.setColor4f(col)
    if stroke is not None:
        p.setStyle(skia.Paint.kStroke_Style); p.setStrokeWidth(stroke)
        if cap: p.setStrokeCap(skia.Paint.kRound_Cap); p.setStrokeJoin(skia.Paint.kRound_Join)
    if blur: p.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, blur))
    return p

def wrap(text, f, maxw):
    words = text.split(); lines = []; cur = ""
    for w in words:
        t = (cur + " " + w).strip()
        if f.measureText(t) <= maxw or not cur: cur = t
        else: lines.append(cur); cur = w
    if cur: lines.append(cur)
    return lines

def spaced(canvas, text, x, y, f, p, spacing, align="left"):
    widths = [f.measureText(ch) for ch in text]
    total = sum(widths) + spacing * (len(text) - 1)
    if align == "center": x -= total / 2
    elif align == "right": x -= total
    for ch, w in zip(text, widths):
        canvas.drawString(ch, x, y, f, p); x += w + spacing
    return total

def encoder(path, w, h, fps, crf=18, preset="medium"):
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
           "-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv420p", "-threads", "2", path]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)
