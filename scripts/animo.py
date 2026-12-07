import sys, math, numpy as np, skia, soundfile as sf
sys.path.insert(0, "/tmp/claude-0/s/814671669669/scratchpad/scripts")
from common import *
from timings import ANIMO, ANIMO_CHORUS

W, H, FPS = 1920, 1080, 30
DUR = 183.24
TITLE = "Ánimo, Compa"
ARTIST = "benedittu"
STATEMENT = "Video Oficial con Letra"
COPY = "© 2026 benedittu · Todos los derechos reservados"
POPB = "Poppins-ExtraBold.ttf"; POPS = "Poppins-SemiBold.ttf"; POPR = "Poppins-Regular.ttf"
BUNGEE = "Bungee-Regular.ttf"; MONO = "Monoton-Regular.ttf"

BCX, BCY, R = 960, 318, 190

# ------------------------------------------------ audio envelope (kick pulses)
def build_env():
    x, sr = sf.read("/tmp/claude-0/s/814671669669/scratchpad/w/animo.remix.wav", dtype="float32", always_2d=True)
    x = x.mean(1)
    from scipy.signal import butter, sosfilt
    lo = sosfilt(butter(4, 150, "low", fs=sr, output="sos"), x)
    hop = sr // FPS; n = len(x) // hop
    e = np.sqrt((lo[:n * hop].reshape(n, hop) ** 2).mean(1))
    full = np.sqrt((x[:n * hop].reshape(n, hop) ** 2).mean(1))
    # onset-ish: rise over local mean
    k = np.maximum(0, e - np.convolve(e, np.ones(15) / 15, "same"))
    k = k / (np.percentile(k, 98) + 1e-9)
    # decay smoothing
    out = np.zeros_like(k); v = 0
    for i in range(n):
        v = max(k[i], v * 0.82); out[i] = v
    lvl = full / (np.percentile(full, 95) + 1e-9)
    return np.clip(out, 0, 1.3), np.clip(lvl, 0, 1.2)
KICK, LEVEL = build_env()
def kick(t):
    i = int(t * FPS); return float(KICK[min(i, len(KICK) - 1)])
def level(t):
    i = int(t * FPS); return float(LEVEL[min(i, len(LEVEL) - 1)])

def chorus_amt(t):
    a = 0.0
    for (s, e) in ANIMO_CHORUS:
        a = max(a, ease((t - s) / 1.6) * (1 - ease((t - (e - 1.4)) / 1.6)))
    return a

def chorus_idx(t):
    for k, (s, e) in enumerate(ANIMO_CHORUS):
        if s - 2 <= t <= e + 2: return k
    return -1

# ------------------------------------------------ palettes
PALS = [
    [(1.0, 0.25, 0.65), (0.25, 0.65, 1.0), (1.0, 0.80, 0.25), (0.55, 0.30, 1.0)],
    [(0.20, 1.00, 0.75), (1.0, 0.35, 0.30), (0.35, 0.45, 1.0), (1.0, 0.90, 0.40)],
    [(1.0, 0.55, 0.15), (0.85, 0.25, 1.0), (0.20, 0.90, 1.0), (1.0, 0.30, 0.50)],
    [(0.40, 0.35, 1.0), (1.0, 0.85, 0.30), (1.0, 0.25, 0.40), (0.25, 1.00, 0.55)],
]
def palette(t):
    period = 6.0 if chorus_amt(t) < 0.5 else 3.0
    p = t / period; i = int(p); f = ease((p - i) / 0.25 if (p - i) < 0.25 else 1.0)
    a = np.array(PALS[i % 4]); b = np.array(PALS[(i + 1) % 4])
    # crossfade at the start of each period from previous palette
    prev = np.array(PALS[(i - 1) % 4])
    return prev * (1 - f) + a * f

# ------------------------------------------------ disco ball geometry
NLAT = 30
rng = np.random.default_rng(4)
band_n = [max(6, int(round(2 * NLAT * math.cos((i + 0.5) / NLAT * math.pi - math.pi / 2)))) for i in range(NLAT)]
band_off = np.cumsum([0] + band_n[:-1])
NT = sum(band_n)
tile_lat = np.zeros(NT); tile_lon = np.zeros(NT)
for i in range(NLAT):
    for j in range(band_n[i]):
        k = band_off[i] + j
        tile_lat[k] = (i + 0.5) / NLAT * math.pi - math.pi / 2
        tile_lon[k] = (j + 0.5) / band_n[i] * 2 * math.pi
tile_lat += rng.normal(0, 0.018, NT); tile_lon += rng.normal(0, 0.03, NT)
tile_tw = rng.random(NT) * 6.28
tile_tint = 0.85 + 0.3 * rng.random(NT)

BS = 2 * R + 4
yy, xx = np.mgrid[0:BS, 0:BS].astype(np.float32)
nx = (xx - BS / 2 + 0.5) / R; ny = (yy - BS / 2 + 0.5) / R
rr = nx * nx + ny * ny
inside = rr < 1.0
nz = np.sqrt(np.clip(1 - rr, 0, 1))
plat = np.arcsin(np.clip(-ny, -1, 1))              # +up
plon0 = np.arctan2(nx, nz)                          # 0 facing camera
band = np.clip(((plat + math.pi / 2) / math.pi * NLAT).astype(np.int32), 0, NLAT - 1)
bandfrac = (plat + math.pi / 2) / math.pi * NLAT - band
BN = np.array(band_n)[band]; BO = band_off[band]
alpha_edge = np.clip((1 - np.sqrt(rr)) * R * 1.0 + 0.5, 0, 1)
limb = (0.55 + 0.45 * nz)[..., None]

LIGHT_DIRS = np.array([[-0.55, 0.55, 0.62], [0.6, 0.45, 0.66], [-0.2, -0.35, 0.92], [0.35, 0.05, 0.94]])
LIGHT_DIRS /= np.linalg.norm(LIGHT_DIRS, axis=1, keepdims=True)

def ball_rgba(t, theta, pal, boost):
    # per tile shading
    lon = tile_lon - theta
    n = np.stack([np.cos(tile_lat) * np.sin(lon), np.sin(tile_lat), np.cos(tile_lat) * np.cos(lon)], 1)
    Rv = 2 * n[:, 2:3] * n - np.array([0, 0, 1.0])
    col = np.zeros((NT, 3))
    env = 0.20 + 0.14 * np.clip(Rv[:, 1], -1, 1) + 0.08 * np.clip(Rv[:, 0], -1, 1)
    col += env[:, None] * np.array([0.75, 0.75, 0.85])
    spec = np.zeros(NT)
    for k in range(4):
        d = np.clip(Rv @ LIGHT_DIRS[k], 0, 1)
        s = d ** 70 * 1.6 + d ** 12 * 0.18
        col += s[:, None] * pal[k] * boost
        spec += s
    tw = np.clip(np.sin(t * 7.0 + tile_tw) - 0.94, 0, 1) * 12
    col += tw[:, None] * 0.6
    col *= tile_tint[:, None]
    # per pixel
    lonp = plon0 + theta
    j = np.floor((lonp % (2 * math.pi)) / (2 * math.pi) * BN).astype(np.int32) % BN
    idx = BO + j
    pc = col[idx]
    fu = ((lonp % (2 * math.pi)) / (2 * math.pi) * BN) % 1.0
    grout = (np.minimum(fu, 1 - fu) < 0.07) | (np.minimum(bandfrac, 1 - bandfrac) < 0.07)
    shade = (0.82 + 0.25 * fu)[..., None]
    pc = pc * shade
    pc = np.where(grout[..., None], np.array([0.03, 0.03, 0.04]), pc)
    pc = pc * limb
    a = alpha_edge * inside
    return pc, a, n, spec

# ------------------------------------------------ spots on the walls
NS = 220
srng = np.random.default_rng(8)
S_LON = srng.random(NS) * 2 * math.pi
S_LAT = np.arcsin(srng.uniform(-0.85, 0.9, NS))
S_K = srng.integers(0, 4, NS)
S_SZ = srng.uniform(3, 11, NS)

def make_sprite(sz=64, hard=0.35):
    yy, xx = np.mgrid[0:sz, 0:sz].astype(np.float32)
    d = np.hypot(xx - sz / 2 + 0.5, yy - sz / 2 + 0.5) / (sz / 2)
    a = np.clip(1 - d, 0, 1) ** 1.5 * 0.7 + smooth(hard + 0.12, hard, d) * 0.6
    return to_skimage(np.ones((sz, sz, 3)), np.clip(a, 0, 1))
def make_star(sz=128):
    yy, xx = np.mgrid[0:sz, 0:sz].astype(np.float32)
    dx = np.abs(xx - sz / 2 + 0.5) / (sz / 2); dy = np.abs(yy - sz / 2 + 0.5) / (sz / 2)
    a = np.exp(-dy * 40) * (1 - dx) ** 2 + np.exp(-dx * 40) * (1 - dy) ** 2
    a += np.exp(-np.hypot(dx, dy) * 9) * 0.9
    return to_skimage(np.ones((sz, sz, 3)), np.clip(a, 0, 1))

# ------------------------------------------------ lyrics
LINES = [(t, s, l) for (t, s, l) in ANIMO]
FIRST = LINES[0][0]
def cur_index(t):
    i = -1
    for k, (st, _, _) in enumerate(LINES):
        if t >= st - 0.12: i = k
    return i

class Renderer:
    def __init__(self):
        yy_, xx_ = np.mgrid[0:H, 0:W].astype(np.float32)
        d = np.hypot((xx_ - W / 2) / W, (yy_ - 380) / H)
        bg = np.array([0.05, 0.03, 0.10]) * (1 - smooth(0.0, 0.75, d))[..., None] + np.array([0.012, 0.01, 0.02])
        # floor glow strip
        bg += (smooth(860, 1080, yy_) * 0.04)[..., None] * np.array([0.6, 0.4, 1.0])
        self.bg = to_skimage(bg)
        hz = fbm(W, H // 2, 6, seed=9, base=3, sx=1.0, sy=1.6)
        hz = np.concatenate([hz, hz[:, ::-1]], 1)
        self.haze = to_skimage(np.ones((H // 2, 2 * W, 3)), smooth(0.4, 0.95, hz) * 0.5)
        self.sprite = make_sprite(); self.star = make_star()
        self.surf = skia.Surface(W, H)
        self.samp = skia.SamplingOptions(skia.FilterMode.kLinear)
        self.ballbuf = np.zeros((BS, BS, 4), np.uint8)

    def draw_ball(self, cv, t, theta, pal, boost, open_d, core):
        pc, a, n, spec = ball_rgba(t, theta, pal, boost)
        rgba = np.dstack([np.clip(pc, 0, 1) * a[..., None], a])
        img = skia.Image.fromarray(np.ascontiguousarray((rgba * 255).astype(np.uint8)), colorType=skia.kRGBA_8888_ColorType, alphaType=skia.kPremul_AlphaType)
        x0, y0 = BCX - BS / 2, BCY - BS / 2
        if open_d < 0.5:
            cv.drawImage(img, x0, y0, self.samp)
        else:
            tilt = open_d / 120.0 * 6
            # glowing core between halves
            cc = np.array(pal[int(t * 2) % 4]) * 0.4 + 0.6
            p = skia.Paint(AntiAlias=True)
            p.setShader(skia.GradientShader.MakeRadial(skia.Point(BCX, BCY), R * (0.9 + 0.5 * core),
                [skia.Color4f(1, 1, 1, 1).toColor(), skia.Color4f(*cc, 0.85).toColor(), skia.Color4f(*cc, 0).toColor()], [0, 0.25, 1]))
            p.setBlendMode(skia.BlendMode.kPlus)
            cv.save(); cv.scale(1, 1); cv.drawOval(skia.Rect.MakeLTRB(BCX - R * 1.6, BCY - open_d * 1.6 - 40, BCX + R * 1.6, BCY + open_d * 1.6 + 40), p); cv.restore()
            # bottom half (with visible inner rim ellipse)
            cv.save()
            cv.translate(BCX, BCY + open_d); cv.rotate(-tilt * 0.3); cv.translate(-BCX, -BCY)
            cv.clipRect(skia.Rect.MakeLTRB(x0, BCY, x0 + BS, y0 + BS))
            cv.drawImage(img, x0, y0, self.samp)
            cv.restore()
            cv.save()
            cv.translate(BCX, BCY + open_d); cv.rotate(-tilt * 0.3)
            er = skia.Rect.MakeLTRB(-R, -R * 0.16, R, R * 0.16)
            cv.drawOval(er, paint(C(0.10, 0.09, 0.12)))
            pi_ = skia.Paint(AntiAlias=True)
            pi_.setShader(skia.GradientShader.MakeRadial(skia.Point(0, 0), R, [skia.Color4f(1, 1, 0.95, 1).toColor(), skia.Color4f(*cc, 0.9).toColor(), skia.Color4f(*cc * 0.3, 1).toColor()], [0, 0.5, 1]))
            cv.save(); cv.scale(1, 0.16); cv.drawCircle(0, 0, R * 0.93, pi_); cv.restore()
            cv.drawOval(er, paint(C(0.85, 0.85, 0.9, 0.9), 2.5))
            cv.restore()
            # top half
            cv.save()
            cv.translate(BCX, BCY - open_d); cv.rotate(tilt); cv.translate(-BCX, -BCY)
            cv.clipRect(skia.Rect.MakeLTRB(x0, y0, x0 + BS, BCY + 0.5))
            cv.drawImage(img, x0, y0, self.samp)
            cv.restore()
            cv.save()
            cv.translate(BCX, BCY - open_d); cv.rotate(tilt)
            cv.drawLine(-R, 0, R, 0, paint(C(0.85, 0.85, 0.9, 0.8), 3))
            cv.restore()
        # glints
        vis = np.where((n[:, 2] > 0.25) & (spec > 0.9))[0]
        vis = vis[np.argsort(-spec[vis])][:22]
        sp = skia.Paint(); sp.setBlendMode(skia.BlendMode.kPlus)
        for k in vis:
            gx = BCX + R * n[k, 0]; gy = BCY - R * n[k, 1]
            if open_d > 0.5:
                gy += -open_d if n[k, 1] > 0 else open_d
            s = 26 + 34 * min(1.5, spec[k] - 0.9)
            sp.setAlphaf(min(1.0, 0.35 + 0.4 * (spec[k] - 0.9)))
            cv.drawImageRect(self.star, skia.Rect.MakeXYWH(gx - s / 2, gy - s / 2, s, s), self.samp, sp)

    def frame(self, t):
        cv = self.surf.getCanvas()
        ch = chorus_amt(t); kk = kick(t); lv = level(t)
        pal = palette(t)
        ci = chorus_idx(t)
        big = 1.0 if ci == len(ANIMO_CHORUS) - 1 else 0.75
        open_d = 62 * big * ch * (0.9 + 0.1 * kk)
        theta = t * 0.45 + 0.9 * sum(max(0, min(t, e) - s) for (s, e) in ANIMO_CHORUS)  # spins faster in chorus
        cv.drawImage(self.bg, 0, 0, self.samp)
        # haze lit by palette
        hp = skia.Paint(); hp.setAlphaf(0.18 + 0.12 * lv + 0.15 * ch)
        hp.setColorFilter(skia.ColorFilters.Blend(skia.Color4f(*pal[0], 1).toColor(), skia.BlendMode.kModulate))
        off = -((t * 14) % (2 * W))
        cv.save(); cv.scale(1, 2)
        cv.drawImage(self.haze, off, 0, self.samp, hp); cv.drawImage(self.haze, off + 2 * W, 0, self.samp, hp)
        cv.restore()
        # beams
        nb = 6 + int(6 * ch)
        bp = skia.Paint(AntiAlias=True); bp.setBlendMode(skia.BlendMode.kPlus)
        for b in range(nb):
            ang = theta * 1.4 + b * 2 * math.pi / nb + 0.3 * math.sin(t * 0.5 + b)
            col = pal[b % 4]
            L = 1500; wdt = 0.05 + 0.02 * math.sin(t + b)
            a = (0.10 + 0.10 * kk + 0.12 * ch)
            path = skia.Path(); path.moveTo(BCX, BCY)
            path.lineTo(BCX + L * math.cos(ang - wdt), BCY + L * math.sin(ang - wdt) * 0.8)
            path.lineTo(BCX + L * math.cos(ang + wdt), BCY + L * math.sin(ang + wdt) * 0.8); path.close()
            bp.setShader(skia.GradientShader.MakeRadial(skia.Point(BCX, BCY), L, [skia.Color4f(*col, a).toColor(), skia.Color4f(*col, 0).toColor()]))
            cv.drawPath(path, bp)
        # wall spots
        sp = skia.Paint(); sp.setBlendMode(skia.BlendMode.kPlus)
        lon = S_LON + theta * 2
        for k in range(NS):
            c = math.cos(lon[k])
            if c < -0.1: continue
            x = W / 2 + 1150 * math.sin(lon[k]); y = 420 - 620 * math.sin(S_LAT[k]) / (0.8 + 0.2 * c)
            if abs(x - BCX) < R * 1.05 and abs(y - BCY) < R * 1.05 + open_d: continue
            s = S_SZ[k] * (1.6 + 0.6 * c) * (1 + 0.35 * kk) * (1 + 0.5 * ch)
            col = pal[S_K[k]]
            sp.setColorFilter(skia.ColorFilters.Blend(skia.Color4f(*col, 1).toColor(), skia.BlendMode.kModulate))
            sp.setAlphaf(min(1, (0.35 + 0.65 * c) * (0.55 + 0.35 * lv + 0.3 * ch)))
            cv.drawImageRect(self.sprite, skia.Rect.MakeXYWH(x - s, y - s, 2 * s, 2 * s), self.samp, sp)
        # hanging rod
        ytop = BCY - R - open_d
        cv.drawLine(BCX, 0, BCX, ytop + 6, paint(C(0.35, 0.35, 0.4), 4, cap=False))
        cv.drawRect(skia.Rect.MakeLTRB(BCX - 12, ytop - 6, BCX + 12, ytop + 8), paint(C(0.45, 0.45, 0.5)))
        # big halo behind ball
        hp = skia.Paint(AntiAlias=True); hp.setBlendMode(skia.BlendMode.kPlus)
        ha = 0.10 + 0.12 * kk + 0.2 * ch
        hp.setShader(skia.GradientShader.MakeRadial(skia.Point(BCX, BCY), R * 2.6, [skia.Color4f(*pal[1], ha).toColor(), skia.Color4f(*pal[1], 0).toColor()]))
        cv.drawCircle(BCX, BCY, R * 2.6, hp)
        boost = 0.9 + 0.5 * kk + 0.4 * ch
        self.draw_ball(cv, t, theta, pal, boost, open_d, kk)
        # chorus burst particles (confetti sparks)
        if ch > 0.02:
            self.draw_burst(cv, t, ch * big, pal)
        self.draw_text(cv, t, pal, ch)
        fade = min(ease(t / 1.2), 1 - ease((t - (DUR - 2.5)) / 2.4))
        if fade < 1: cv.drawRect(skia.Rect.MakeWH(W, H), paint(C(0, 0, 0, 1 - fade)))
        return self.surf

    def draw_burst(self, cv, t, amt, pal):
        rng = np.random.default_rng(int(t * 2))  # stable within half-second batches
        sp = skia.Paint(); sp.setBlendMode(skia.BlendMode.kPlus)
        for b in range(2):
            base = math.floor(t * 2) / 2 - b * 0.5
            r2 = np.random.default_rng(int(base * 2) + 1000)
            for k in range(46):
                age = t - base
                if age < 0 or age > 1.8: continue
                ang = r2.uniform(-math.pi, math.pi); spd = r2.uniform(250, 720)
                x = BCX + math.cos(ang) * spd * age; y = BCY + math.sin(ang) * spd * age * 0.75 + 160 * age * age
                s = r2.uniform(4, 10) * (1 - age / 1.8)
                col = pal[k % 4]
                sp.setColorFilter(skia.ColorFilters.Blend(skia.Color4f(*col, 1).toColor(), skia.BlendMode.kModulate))
                sp.setAlphaf(max(0, amt * (1 - age / 1.8)))
                cv.drawImageRect(self.sprite, skia.Rect.MakeXYWH(x - s * 2, y - s * 2, s * 4, s * 4), self.samp, sp)

    def draw_text(self, cv, t, pal, ch):
        # header
        a = ease((t - 1.0) / 2.0) * (1 - ease((t - (DUR - 3.0)) / 2.5))
        fb = font(BUNGEE, 34)
        cv.drawString(TITLE.upper(), 56, 86, fb, paint(C(*pal[0], 0.6 * a), blur=10))
        cv.drawString(TITLE.upper(), 56, 86, fb, paint(C(1, 1, 1, a)))
        spaced(cv, ARTIST.upper(), 58, 122, font(POPS, 18), paint(C(1, 1, 1, 0.85 * a)), 7)
        spaced(cv, STATEMENT.upper(), 58, 148, font(POPR, 13), paint(C(1, 1, 1, 0.6 * a)), 4)
        fc = font(POPR, 13)
        cv.drawString(COPY, W - 56 - fc.measureText(COPY), 1046, fc, paint(C(1, 1, 1, 0.5 * a)))
        # intro title card
        a = ease((t - 0.8) / 1.8) * (1 - ease((t - (FIRST - 1.8)) / 1.0))
        if a > 0.01:
            fm = font(MONO, 120)
            tx = TITLE.upper(); w = fm.measureText(tx)
            for bl, al in ((24, 0.7), (8, 0.8)):
                cv.drawString(tx, W / 2 - w / 2, 760, fm, paint(C(*pal[0], al * a), blur=bl))
            cv.drawString(tx, W / 2 - w / 2, 760, fm, paint(C(1, 0.96, 0.98, a)))
            spaced(cv, ARTIST.upper(), W / 2, 840, font(POPS, 30), paint(C(1, 1, 1, a)), 12, "center")
            spaced(cv, STATEMENT.upper(), W / 2, 885, font(POPR, 18), paint(C(1, 1, 1, 0.7 * a)), 6, "center")
        # outro card
        a = ease((t - 166) / 2.0) * (1 - ease((t - (DUR - 3.0)) / 2.5))
        if a > 0.01:
            f1 = font(POPB, 64); s = "Gracias por escuchar"
            cv.drawString(s, W / 2 - f1.measureText(s) / 2, 760, f1, paint(C(*pal[2], 0.6 * a), blur=14))
            cv.drawString(s, W / 2 - f1.measureText(s) / 2, 760, f1, paint(C(1, 1, 1, a)))
            spaced(cv, (TITLE + " · " + ARTIST).upper(), W / 2, 830, font(POPS, 24), paint(C(1, 1, 1, 0.9 * a)), 6, "center")
            fcc = font(POPR, 16)
            cv.drawString(COPY, W / 2 - fcc.measureText(COPY) / 2, 880, fcc, paint(C(1, 1, 1, 0.55 * a)))
        # lyrics
        i = cur_index(t)
        if i < 0: return
        vis = ease((t - (FIRST - 0.8)) / 0.8) * (1 - ease((t - 164.5) / 1.0))
        if vis <= 0: return
        st = LINES[i][0] - 0.12
        p = ease((t - st) / 0.4)
        big = font(POPB, 74 if ch < 0.5 else 80)
        small = font(POPS, 34)
        cy = 790
        # previous line slides up and fades
        if i > 0 and LINES[i - 1][2] and p < 1:
            s = LINES[i - 1][2]; y = cy - 110 * p
            cv.drawString(s, W / 2 - big.measureText(s) / 2, y, big, paint(C(1, 1, 1, (1 - p) * vis)))
        cur = LINES[i][2]
        if cur:
            pop = 1 + 0.08 * (1 - p) * (1 if p < 1 else 0)
            kk = kick(t)
            y = cy + 40 * (1 - p)
            cv.save(); cv.translate(W / 2, y); cv.scale(pop + 0.02 * kk * ch, pop + 0.02 * kk * ch)
            w = big.measureText(cur)
            glow = pal[(i) % 4]
            cv.drawString(cur, -w / 2, 0, big, paint(C(*glow, (0.55 + 0.3 * ch) * p * vis), blur=18))
            cv.drawString(cur, -w / 2, 0, big, paint(C(*glow, 0.6 * p * vis), blur=5))
            cv.drawString(cur, -w / 2, 0, big, paint(C(1, 1, 1, p * vis)))
            cv.restore()
            # sweep underline showing line progress
            nxt = LINES[i + 1][0] if i + 1 < len(LINES) else st + 4
            q = np.clip((t - st) / max(0.5, nxt - st - 0.2), 0, 1)
            uw = min(w, 900)
            cv.drawLine(W / 2 - uw / 2, cy + 30, W / 2 - uw / 2 + uw * q, cy + 30, paint(C(*glow, 0.9 * p * vis), 4))
        else:
            fm = font(BUNGEE, 40); s = "♪  ♪  ♪"
            fm2 = font("../fonts/Poppins-Regular.ttf", 40) if False else fm
            s = "· · ·"
            cv.drawString(s, W / 2 - fm.measureText(s) / 2, cy, fm, paint(C(1, 1, 1, 0.6 * p * vis)))
        # next line preview
        if i + 1 < len(LINES) and LINES[i + 1][2]:
            s = LINES[i + 1][2]
            cv.drawString(s, W / 2 - small.measureText(s) / 2, cy + 100, small, paint(C(1, 1, 1, 0.42 * vis * p)))
        # section tag
        sec = LINES[i][1] or "Instrumental"
        spaced(cv, sec.upper(), W / 2, cy - 120, font(POPS, 17), paint(C(*pal[3], 0.85 * vis)), 6, "center")

def main():
    mode = sys.argv[1]
    R_ = Renderer()
    if mode == "still":
        for ts in sys.argv[3:]:
            t = float(ts)
            R_.frame(t).makeImageSnapshot().save(f"{sys.argv[2]}_{int(t*10):05d}.png", skia.kPNG)
    else:
        f0, f1, out = int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
        enc = encoder(out, W, H, FPS)
        for fi in range(f0, f1):
            s = R_.frame(fi / FPS)
            enc.stdin.write(s.makeImageSnapshot().toarray(colorType=skia.kRGBA_8888_ColorType).tobytes())
        enc.stdin.close(); enc.wait()

if __name__ == "__main__":
    main()
