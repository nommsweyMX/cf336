import sys, math, numpy as np, skia
from PIL import Image, ImageFilter
sys.path.insert(0, "/tmp/claude-0/s/814671669669/scratchpad/scripts")
from common import *
from timings import VUELVE, VUELVE_CHORUS

W, H, FPS = 1920, 1080, 30
LW = 960            # left panel width
HY = 360            # horizon
F = 900.0           # focal length (px)
HC = 1.7            # camera height (m)
CX = LW / 2
DUR = 338.4
TITLE = "Vuelve por ese camino"
ARTIST = "benedittu"
STATEMENT = "Video Oficial con Letra"
COPY = "© 2026 benedittu · Todos los derechos reservados"

PLAY = "PlayfairDisplay[wght].ttf"; PLAYI = "PlayfairDisplay-Italic[wght].ttf"
POPB = "Poppins-SemiBold.ttf"; POPR = "Poppins-Regular.ttf"

# ---------------------------------------------------------------- background
def build_background():
    w, h = LW, H
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.zeros((h, w, 3), np.float32)
    # sky gradient
    stops = [(0, (0.10, 0.14, 0.26)), (0.35, (0.27, 0.27, 0.42)), (0.62, (0.62, 0.45, 0.50)),
             (0.85, (0.93, 0.62, 0.45)), (1.0, (1.0, 0.78, 0.55))]
    t = np.clip(yy / HY, 0, 1)
    for c in range(3):
        img[..., c] = np.interp(t, [s[0] for s in stops], [s[1][c] for s in stops])
    sunx, suny = 590.0, 318.0
    d = np.hypot(xx - sunx, (yy - suny) * 1.15)
    glow = np.exp(-d / 320.0) * 0.45 + np.exp(-d / 90.0) * 0.5
    img += glow[..., None] * np.array([1.0, 0.72, 0.42])
    disk = smooth(24, 20, d)
    img = img * (1 - disk[..., None]) + disk[..., None] * np.array([1.0, 0.95, 0.82])
    # clouds
    cl = fbm(w, h, 7, seed=3, base=3, sx=1.0, sy=3.0)
    band = smooth(30, 120, yy) * smooth(330, 200, yy)
    cm = smooth(0.52, 0.72, cl) * band
    lit = np.exp(-np.hypot(xx - sunx, yy - suny) / 260.0)
    ccol = np.stack([0.55 + 0.45 * lit, 0.42 + 0.35 * lit, 0.48 + 0.15 * lit], -1)
    shade = (fbm(w, h, 5, seed=5, base=6) * 0.35 + 0.75)[..., None]
    img = img * (1 - cm[..., None] * 0.7) + (ccol * shade) * cm[..., None] * 0.7

    haze = np.array([0.92, 0.70, 0.56])
    def ridge(base, amp, seed, col, hazemix, octs=7):
        r = base - amp * fbm1d(w, octs, seed, base=3)
        m = smooth(-1.2, 1.2, yy - r[None, :])
        tex = fbm(w, h, 6, seed=seed + 50, base=8, sx=1, sy=2.5)
        depth = np.clip((yy - r[None, :]) / 140.0, 0, 1)
        colr = np.array(col)[None, None, :] * (0.85 + 0.3 * tex[..., None])
        colr = colr * (1 - hazemix) + haze * hazemix
        colr = colr * (1 - depth[..., None] * 0.55) + haze * depth[..., None] * 0.55  # valley mist
        # sunlit rim
        rim = np.exp(-np.abs(yy - r[None, :]) / 2.0) * np.exp(-np.abs(xx - sunx) / 380.0)
        colr = colr + rim[..., None] * np.array([0.5, 0.3, 0.15]) * 0.5
        return img * (1 - m[..., None]) + colr * m[..., None]
    img = ridge(300, 70, 11, (0.50, 0.42, 0.55), 0.55)
    img = ridge(335, 60, 12, (0.38, 0.32, 0.44), 0.42)
    img = ridge(362, 46, 13, (0.27, 0.24, 0.33), 0.30)

    rock = fbm(w, h, 7, seed=21, base=6, sx=1.0, sy=3.0)
    rock2 = fbm(w, h, 6, seed=22, base=24)
    rockc = np.array([0.40, 0.33, 0.29])
    def rockface(pts, light_from_right, fogk, seed):
        m = poly_mask(w, h, pts, 1.2)
        streak = fbm(w, h, 6, seed=seed, base=10, sx=3.0, sy=0.4)
        strata = fbm(w, h, 6, seed=seed + 7, base=4, sx=0.15, sy=4.0)
        crack = np.abs(streak - 0.5) < 0.018
        lightv = 0.25 + 1.0 * rock * (0.6 + 0.8 * streak) + 0.25 * (strata - 0.5)
        lightv = np.where(crack, lightv * 0.7, lightv)
        col = rockc[None, None, :] * lightv[..., None] * (0.75 + 0.5 * rock2[..., None])
        col = col * np.array([1.0, 0.97, 0.95]) + (strata[..., None] - 0.5) * np.array([0.06, 0.03, 0.0])
        return m, col

    # far cliff face (bridge end) + plateau
    far_top = 384 + 5 * (fbm1d(w, 6, 31) - 0.5)
    pts = [(180, far_top[180] + 6)] + [(x, far_top[x]) for x in range(180, 790, 6)] + [(790, 720), (180, 720)]
    m, col = rockface(pts, True, 0, 33)
    fogf = smooth(390, 700, yy)[..., None]
    col = col * 0.8
    col = col * (1 - 0.5) + np.array([0.62, 0.50, 0.50]) * 0.5
    col = col * (1 - fogf) + np.array([0.60, 0.53, 0.58]) * fogf
    img = img * (1 - m[..., None]) + col * m[..., None]

    # chasm mist fill (deep gorge)
    gorge = smooth(470, 900, yy)
    mist = np.array([0.66, 0.58, 0.62]) * (0.9 + 0.1 * fbm(w, h, 5, seed=40, base=4)[..., None])
    # left wall
    jr = np.random.default_rng(5)
    def jag(p0, p1, n, amp):
        out = []
        for k in range(n + 1):
            u = k / n; x = p0[0] + (p1[0] - p0[0]) * u; y = p0[1] + (p1[1] - p0[1]) * u
            out.append((x + (jr.random() - 0.5) * amp * (0.3 + u) + 10 * math.sin(u * 9), y))
        return out
    lwall = [(0, 300), (60, 318), (150, 345), (230, 370), (300, 382)] + jag((330, 386), (300, 560), 14, 14) + jag((300, 560), (170, 880), 22, 30) + [(0, 1000)]
    m, col = rockface(lwall, False, 0, 41)
    depthf = np.clip((xx - 0) / 330.0, 0, 1)[..., None] ** 1.5
    col = col * 0.85 * (1 - depthf * 0.45) + np.array([0.66, 0.53, 0.52]) * depthf * 0.45
    col = col * (1 - 0.6 * smooth(420, 950, yy)[..., None]) + mist * 0.6 * smooth(420, 950, yy)[..., None]
    img = img * (1 - m[..., None]) + col * m[..., None]
    # right wall
    rwall = [(960, 290), (900, 305), (820, 340), (720, 375)] + jag((650, 386), (668, 560), 14, 14) + jag((668, 560), (800, 880), 22, 30) + [(960, 990)]
    m, col = rockface(rwall, True, 0, 42)
    depthf = np.clip((960 - xx) / 330.0, 0, 1)[..., None] ** 1.5
    col = col * (1 - depthf * 0.45) + np.array([0.66, 0.53, 0.52]) * depthf * 0.45
    col = col * (1 - 0.6 * smooth(420, 950, yy)[..., None]) + mist * 0.6 * smooth(420, 950, yy)[..., None]
    img = img * (1 - m[..., None]) + col * m[..., None]
    # mist in gorge between the walls
    gm = poly_mask(w, h, [(330, 690), (640, 690), (760, 860), (900, 1080), (60, 1080), (200, 860)], 30) * gorge
    img = img * (1 - gm[..., None] * 0.35) + mist * gm[..., None] * 0.35

    # trees: far plateau, ridge tops of walls
    rng = np.random.default_rng(7)
    treecanvas = Image.new("L", (w, h), 0)
    from PIL import ImageDraw
    dr = ImageDraw.Draw(treecanvas)
    def tree(x, ybase, hgt):
        wid = hgt * 0.32
        for k in range(5):
            yk = ybase - hgt * k / 5.0
            ww = wid * (1 - k / 6.0)
            dr.polygon([(x - ww, yk), (x + ww, yk), (x, yk - hgt * 0.42)], fill=255)
        dr.line([(x, ybase), (x, ybase - hgt)], fill=255, width=max(1, int(hgt / 25)))
    for x in range(190, 785, 4):
        if rng.random() < 0.55: tree(x + rng.random() * 3, far_top[min(x, w - 1)] + 2, 8 + rng.random() * 18)
    tm = np.asarray(treecanvas.filter(ImageFilter.GaussianBlur(0.6))).astype(np.float32) / 255
    tcol = np.array([0.22, 0.21, 0.26]) * 0.6 + haze * 0.4 * 0.6
    img = img * (1 - tm[..., None]) + tcol * tm[..., None]
    treecanvas = Image.new("L", (w, h), 0); dr = ImageDraw.Draw(treecanvas)
    for i in range(60):   # left ridge trees
        u = rng.random(); x = u * 320; y = 300 + (382 - 300) * (x / 320) ** 1.3
        tree(x, y + 4, 20 + (1 - u) * 60 * rng.random())
    for i in range(60):
        u = rng.random(); x = 960 - u * 310; y = 290 + (386 - 290) * (u) ** 1.3
        tree(x, y + 4, 20 + (1 - u) * 60 * rng.random())
    tm = np.asarray(treecanvas.filter(ImageFilter.GaussianBlur(0.7))).astype(np.float32) / 255
    img = img * (1 - tm[..., None]) + np.array([0.12, 0.12, 0.15]) * tm[..., None]

    # near ground (camera's side): grass / rocks, bridge landing
    ground_top = 770 + 26 * (fbm1d(w, 6, 61) - 0.5) + 0.00022 * (xx[0] - 480) ** 2
    gm = smooth(-1.5, 1.5, yy - ground_top[None, :])
    gtex = fbm(w, h, 7, seed=62, base=10, sx=2.0, sy=1)
    grass = np.stack([0.20 + 0.14 * gtex, 0.19 + 0.12 * gtex, 0.10 + 0.06 * gtex], -1)
    grass *= (0.55 + 0.6 * smooth(1080, 850, yy))[..., None] * 0.9
    sunlit = np.exp(-np.abs(yy - ground_top[None, :]) / 12.0)[..., None] * np.array([0.35, 0.22, 0.10])
    img = img * (1 - gm[..., None]) + (grass + sunlit) * gm[..., None]
    # dirt path under deck start
    pm = poly_mask(w, h, [(400, 772), (560, 772), (760, 1080), (200, 1080)], 18)
    dirt = np.array([0.33, 0.25, 0.18]) * (0.7 + 0.5 * gtex[..., None])
    img = img * (1 - pm[..., None] * 0.8) + dirt * pm[..., None] * 0.8

    # vignette
    v = 1 - 0.38 * smooth(0.45, 1.05, np.hypot((xx - w / 2) / w, (yy - h / 2) / h) * 1.6)
    img *= v[..., None]
    return np.clip(img, 0, 1)

def build_fog(seed, w, h, density):
    n = fbm(w, h, 7, seed=seed, base=3, sx=1.0, sy=2.2)
    return smooth(0.35, 0.9, n) * density

# ---------------------------------------------------------------- bridge
NP = 92
Z0, Z1 = 2.25, 58.0
SAG = 3.2
HW = 0.75
RAIL = 1.1
rng = np.random.default_rng(11)
PLANK_VAR = 0.78 + 0.4 * rng.random(NP)
PLANK_TILT = (rng.random(NP) - 0.5) * 0.06
PLANK_MISSING = set([int(i) for i in np.where(rng.random(NP) < 0.025)[0] if i > 14])

def bridge_pose(t):
    gust = 0.65 + 0.35 * math.sin(t * 0.21) + 0.15 * math.sin(t * 0.53 + 1.3)
    w = 2 * math.pi / 4.8
    return gust, w

def bridge_point(s, u, v, t, rail_extra=0.0):
    gust, w = bridge_pose(t)
    z = Z0 + (Z1 - Z0) * s
    sp = math.sin(math.pi * s)
    xc = gust * 0.95 * sp * math.sin(w * t - 0.9 * s) + 0.28 * math.sin(2 * math.pi * s) * math.sin(1.63 * w * t + 0.7)
    yd = -SAG * sp - 0.18 * sp * math.sin(0.9 * w * t + 2.0)
    phi = 0.13 * gust * sp * math.sin(w * t - 0.5 - 0.9 * s)
    xc += rail_extra * sp * math.sin(w * t - 1.3 - 0.9 * s) * gust
    x = xc + u * math.cos(phi) - v * math.sin(phi)
    y = yd + u * math.sin(phi) + v * math.cos(phi)
    return x, y, z, phi

def project(x, y, z, cam):
    cx, cy = cam
    return CX + cx + x * F / z, HY + cy + (HC - y) * F / z

HAZE = np.array([0.90, 0.70, 0.58])
def fogmix(col, z):
    k = min(0.82, max(0.0, (z - 3.0) / 62.0) ** 0.8)
    c = np.array(col) * (1 - k) + HAZE * k
    return c

def draw_bridge(cv, t, cam):
    S = np.linspace(0, 1, NP + 1)
    def P(s, u, v, re=0.0):
        x, y, z, phi = bridge_point(s, u, v, t, re)
        return project(x, y, z, cam), z, phi
    # precompute rope polylines
    def rope_pts(u, v, re, n=140):
        ss = np.linspace(0, 1, n)
        pts = []
        for s in ss:
            (px, py), z, _ = P(s, u, v, re)
            # rails sag slightly between posts more than deck
            pts.append((px, py, z))
        return pts
    railL = rope_pts(-HW - 0.05, RAIL, 0.12)
    railR = rope_pts(HW + 0.05, RAIL, 0.12)
    deckL = rope_pts(-HW, 0.02, 0.0)
    deckR = rope_pts(HW, 0.02, 0.0)

    def draw_rope(pts, i0, i1, base=0.045):
        for i in range(i1 - 1, i0 - 1, -1):
            (x0, y0, z0), (x1, y1, z1) = pts[i], pts[i + 1]
            zz = (z0 + z1) / 2; wpx = max(0.8, base * F / zz)
            c = fogmix((0.30, 0.22, 0.15), zz); hi = fogmix((0.78, 0.62, 0.42), zz)
            cv.drawLine(x0, y0, x1, y1, paint(C(*c), wpx))
            if wpx > 2.5:
                cv.drawLine(x0, y0 - wpx * 0.18, x1, y1 - wpx * 0.18, paint(C(*hi, 0.55), wpx * 0.35))

    # planks + suspenders, far to near, ropes interleaved by chunks
    chunks = 8
    nr = len(railL) - 1
    for ch in range(chunks - 1, -1, -1):
        sa, sb = ch / chunks, (ch + 1) / chunks
        idx = [i for i in range(NP) if sa <= (i + 0.5) / NP < sb]
        for i in reversed(idx):
            if i in PLANK_MISSING: continue
            s0 = S[i] + 0.12 / NP; s1 = S[i + 1] - 0.22 / NP
            (a, za, phi) = P(s0, -HW - 0.08, 0.0); (b, _, _) = P(s0, HW + 0.08, 0.0)
            (c2, zc, _) = P(s1, HW + 0.08, 0.0); (d, _, _) = P(s1, -HW - 0.08, 0.0)
            z = (za + zc) / 2
            shade = 1.0 - 1.8 * phi + PLANK_TILT[i]
            base = np.array([0.46, 0.32, 0.20]) * PLANK_VAR[i] * shade
            col = fogmix(base, z)
            path = skia.Path(); path.moveTo(*a); path.lineTo(*b); path.lineTo(*c2); path.lineTo(*d); path.close()
            cv.drawPath(path, paint(C(*col)))
            # front edge (thickness) darker
            th = 0.05
            (a2, _, _) = P(s0, -HW - 0.08, -th); (b2, _, _) = P(s0, HW + 0.08, -th)
            path = skia.Path(); path.moveTo(*a); path.lineTo(*b); path.lineTo(*b2); path.lineTo(*a2); path.close()
            cv.drawPath(path, paint(C(*fogmix(base * 0.45, z))))
            # wood grain line / sunlit highlight
            if z < 20:
                gcol = fogmix(base * 1.35, z)
                m1 = ((a[0] + d[0]) / 2, (a[1] + d[1]) / 2); m2 = ((b[0] + c2[0]) / 2, (b[1] + c2[1]) / 2)
                cv.drawLine(m1[0], m1[1], m2[0], m2[1], paint(C(*gcol, 0.35), max(0.6, 0.012 * F / z)))
            # vertical suspender cords every other plank
            if i % 2 == 0:
                sm = (S[i] + S[i + 1]) / 2
                for u in (-1, 1):
                    (p0, zz, _) = P(sm, u * HW, 0.0); (p1, _, _) = P(sm, u * (HW + 0.05), RAIL, 0.12)
                    wpx = max(0.6, 0.022 * F / zz)
                    cv.drawLine(p0[0], p0[1], p1[0], p1[1], paint(C(*fogmix((0.40, 0.31, 0.21), zz)), wpx))
                    if zz < 25 and i % 4 == 0:  # diagonal net strand
                        (p2, _, _) = P(min(1, sm + 2.0 / NP), u * (HW + 0.03), RAIL * 0.5, 0.06)
                        cv.drawLine(p0[0], p0[1], p2[0], p2[1], paint(C(*fogmix((0.40, 0.31, 0.21), zz), 0.8), wpx * 0.7))
        i0 = int(sa * nr); i1 = int(sb * nr)
        for pts in (deckL, deckR):
            draw_rope(pts, i0, i1, 0.05)
        for pts in (railL, railR):
            draw_rope(pts, i0, i1, 0.055)

    # far posts
    for u in (-1, 1):
        (p0, z, _) = P(1.0, u * (HW + 0.1), -0.2); (p1, _, _) = P(1.0, u * (HW + 0.1), RAIL + 0.35)
        cv.drawLine(p0[0], p0[1], p1[0], p1[1], paint(C(*fogmix((0.25, 0.18, 0.12), z)), max(1.5, 0.18 * F / z), cap=False))
    # near anchor posts (big, foreground) + rope wraps
    for u in (-1, 1):
        xw = u * 1.05; z = Z0 - 0.05
        top = project(xw, 1.55, z, cam); bot = project(xw, -1.2, z, cam)
        wpx = 0.22 * F / z
        x0 = top[0] - wpx / 2
        r = skia.Rect.MakeLTRB(x0, top[1], x0 + wpx, bot[1])
        sh = skia.GradientShader.MakeLinear([skia.Point(x0, 0), skia.Point(x0 + wpx, 0)],
            [skia.Color4f(0.16, 0.10, 0.06, 1).toColor(), skia.Color4f(0.48, 0.33, 0.20, 1).toColor(), skia.Color4f(0.22, 0.14, 0.08, 1).toColor()] if u > 0 else
            [skia.Color4f(0.22, 0.14, 0.08, 1).toColor(), skia.Color4f(0.50, 0.35, 0.22, 1).toColor(), skia.Color4f(0.14, 0.09, 0.05, 1).toColor()],
            [0.0, 0.62 if u < 0 else 0.38, 1.0])
        p = skia.Paint(AntiAlias=True); p.setShader(sh)
        cv.drawRect(r, p)
        # post cap + grain
        cv.drawOval(skia.Rect.MakeLTRB(x0, top[1] - wpx * 0.12, x0 + wpx, top[1] + wpx * 0.12), paint(C(0.55, 0.42, 0.30)))
        g = np.random.default_rng(5 + u)
        for k in range(9):
            gx = x0 + wpx * (0.1 + 0.8 * g.random())
            cv.drawLine(gx, top[1] + 10, gx + g.normal() * 2, bot[1], paint(C(0.12, 0.07, 0.04, 0.35), 1.2))
        # rope wraps
        for yv in (1.05, 0.0):
            pw = project(xw, yv, z, cam)
            for k in range(4):
                yy = pw[1] + k * 7 - 10
                cv.drawLine(x0 - 2, yy, x0 + wpx + 2, yy + 4, paint(C(0.62, 0.50, 0.34), 5))
                cv.drawLine(x0 - 2, yy - 1.5, x0 + wpx + 2, yy + 2.5, paint(C(0.85, 0.72, 0.52, 0.6), 1.5))

# ---------------------------------------------------------------- birds
BIRDS = []
_r = np.random.default_rng(99)
for k in range(14):
    t0 = _r.uniform(0, DUR); BIRDS.append((t0, _r.uniform(140, 330), _r.uniform(25, 45) * (1 if _r.random() < 0.5 else -1), _r.uniform(0.6, 1.2), _r.uniform(0, 6)))
def draw_birds(cv, t, cam):
    for (t0, y0, vx, sc, ph) in BIRDS:
        dt = t - t0
        if dt < 0 or dt > 30: continue
        x = (-40 + vx * dt) if vx > 0 else (LW + 40 + vx * dt)
        y = y0 + 12 * math.sin(dt * 0.6 + ph)
        for j in range(3):
            bx = x - j * 18 * np.sign(vx); by = y + j * 9 * (1 if j % 2 else -0.6)
            flap = math.sin(dt * 9 + j + ph)
            s = 6 * sc
            path = skia.Path(); path.moveTo(bx - s, by - s * 0.5 * flap); path.quadTo(bx - s * 0.4, by - s * 0.2, bx, by)
            path.quadTo(bx + s * 0.4, by - s * 0.2, bx + s, by - s * 0.5 * flap)
            cv.drawPath(path, paint(C(0.14, 0.12, 0.16, 0.8), 1.6 * sc))

# ---------------------------------------------------------------- lyrics panel
LINES = [(t, sec, (l if l else "· · ·")) for (t, sec, l) in VUELVE]
FIRST = LINES[0][0]
LYR_X = LW + 90
LYR_W = 960 - 170
FSIZE = 46
_lf = None
LAYOUT = None
def layout():
    global LAYOUT, _lf
    if LAYOUT: return LAYOUT
    _lf = font(PLAY, FSIZE)
    lay = []; y = 0
    for (t, sec, l) in LINES:
        wl = wrap(l, _lf, LYR_W)
        h = len(wl) * FSIZE * 1.22
        lay.append((y, h, wl)); y += h + 34
    LAYOUT = lay
    return lay

def cur_index(t):
    i = -1
    for k, (st, _, _) in enumerate(LINES):
        if t >= st - 0.15: i = k
    return i

def draw_lyrics(cv, t):
    lay = layout()
    i = cur_index(t)
    if i < 0: return
    # smooth scroll position
    def center_of(k): y, h, _ = lay[k]; return y + h / 2
    st = LINES[i][0] - 0.15
    p = ease((t - st) / 0.55)
    prev_c = center_of(i - 1) if i > 0 else center_of(0) - 120
    scroll = prev_c + (center_of(i) - prev_c) * p
    vis = ease((t - (FIRST - 1.6)) / 1.2)
    endfade = 1 - ease((t - 309.5) / 1.5)
    vis *= endfade
    if vis <= 0: return
    cv.save()
    cv.clipRect(skia.Rect.MakeLTRB(LW, 150, W, 975))
    for k, (y, h, wl) in enumerate(lay):
        yc = 560 + (y - scroll)
        if yc + h < 120 or yc > 1000: continue
        if k == i:
            a = 0.35 + 0.65 * p; sc = 1.0 + 0.06 * p
        elif k == i - 1:
            a = 1.0 - 0.72 * p; sc = 1.06 - 0.06 * p
        elif k < i:
            a = 0.28
            sc = 1.0
        else:
            a = max(0.12, 0.52 - 0.12 * (k - i - 1)); sc = 1.0
        # edge fade
        dc = abs(yc + h / 2 - 560)
        a *= 1 - smooth(230, 380, dc)
        a *= vis
        if a <= 0.01: continue
        cv.save()
        cv.translate(LYR_X, yc); cv.scale(sc, sc)
        italic = wl == ["· · ·"]
        for j, ln in enumerate(wl):
            yy = (j + 0.82) * FSIZE * 1.22
            if k == i and p > 0.05:
                cv.drawString(ln, 0, yy, _lf, paint(C(1.0, 0.72, 0.42, 0.45 * a), blur=14))
            cv.drawString(ln, 0, yy, _lf, paint(C(1.0, 0.97, 0.92, a)))
        if k == i and wl != ["· · ·"]:
            nxt = LINES[i + 1][0] if i + 1 < len(LINES) else st + 5
            q = np.clip((t - st) / max(0.5, nxt - st - 0.3), 0, 1)
            ly = len(wl) * FSIZE * 1.22 + 10
            cv.drawLine(0, ly, 300, ly, paint(C(1, 1, 1, 0.12 * a), 2))
            cv.drawLine(0, ly, 300 * q, ly, paint(C(1.0, 0.75, 0.45, 0.9 * a), 2.5))
        cv.restore()
    cv.restore()
    # section label
    sec = LINES[i][1] if LINES[i][1] else "Instrumental"
    fs = font(POPB, 19)
    a = vis * 0.9
    cv.drawLine(LYR_X, 112, LYR_X + 40, 112, paint(C(1.0, 0.75, 0.45, a), 2))
    spaced(cv, sec.upper(), LYR_X + 56, 119, fs, paint(C(1.0, 0.86, 0.70, a)), 4)

def draw_title_card(cv, t):
    # intro card on the right panel
    a = ease(t / 2.0) * (1 - ease((t - (FIRST - 2.2)) / 1.2))
    if a > 0.01:
        cx = LW + 480
        f1 = font(PLAYI, 92)
        rise = 18 * (1 - ease(t / 3.0))
        cv.drawString("Vuelve por ese", cx - f1.measureText("Vuelve por ese") / 2, 430 + rise, f1, paint(C(1, 0.75, 0.45, 0.35 * a), blur=18))
        cv.drawString("Vuelve por ese", cx - f1.measureText("Vuelve por ese") / 2, 430 + rise, f1, paint(C(1, 0.97, 0.92, a)))
        cv.drawString("camino", cx - f1.measureText("camino") / 2, 530 + rise, f1, paint(C(1, 0.75, 0.45, 0.35 * a), blur=18))
        cv.drawString("camino", cx - f1.measureText("camino") / 2, 530 + rise, f1, paint(C(1, 0.97, 0.92, a)))
        lw_ = 160 * ease((t - 0.8) / 1.5)
        cv.drawLine(cx - lw_, 585, cx + lw_, 585, paint(C(1.0, 0.75, 0.45, a), 2))
        spaced(cv, ARTIST.upper(), cx, 640, font(POPB, 30), paint(C(1, 0.95, 0.88, a * ease((t - 1.2) / 1.5))), 10, "center")
        spaced(cv, STATEMENT.upper(), cx, 690, font(POPR, 18), paint(C(1, 0.86, 0.70, 0.85 * a * ease((t - 1.8) / 1.5))), 6, "center")
    # outro card
    a = ease((t - 311) / 2.0) * (1 - ease((t - (DUR - 3.0)) / 2.5))
    if a > 0.01:
        cx = LW + 480
        f1 = font(PLAYI, 64)
        cv.drawString("Gracias por escuchar", cx - f1.measureText("Gracias por escuchar") / 2, 440, f1, paint(C(1, 0.97, 0.92, a)))
        f2 = font(PLAY, 34)
        cv.drawString(TITLE, cx - f2.measureText(TITLE) / 2, 520, f2, paint(C(1, 0.86, 0.70, a * 0.9)))
        cv.drawLine(cx - 120, 560, cx + 120, 560, paint(C(1.0, 0.75, 0.45, a), 2))
        spaced(cv, ARTIST.upper(), cx, 615, font(POPB, 28), paint(C(1, 0.95, 0.88, a)), 10, "center")
        fc = font(POPR, 16)
        cv.drawString(COPY, cx - fc.measureText(COPY) / 2, 670, fc, paint(C(1, 1, 1, 0.55 * a)))

def draw_branding(cv, t):
    a = ease((t - 1.0) / 2.0) * (1 - ease((t - (DUR - 3.0)) / 2.5))
    # top-left over the scene
    sh = paint(C(0, 0, 0, 0.55 * a), blur=8)
    f1 = font(PLAYI, 44)
    for p in (sh, paint(C(1, 0.97, 0.92, a))):
        cv.drawString(TITLE, 48, 92, f1, p)
    spaced(cv, ARTIST.upper(), 50, 132, font(POPB, 20), paint(C(0, 0, 0, 0.5 * a), blur=6), 7)
    spaced(cv, ARTIST.upper(), 50, 132, font(POPB, 20), paint(C(1, 0.88, 0.72, a)), 7)
    spaced(cv, STATEMENT.upper(), 50, 160, font(POPR, 14), paint(C(0, 0, 0, 0.5 * a), blur=5), 4)
    spaced(cv, STATEMENT.upper(), 50, 160, font(POPR, 14), paint(C(1, 1, 1, 0.8 * a)), 4)
    fc = font(POPR, 13)
    cv.drawString(COPY, 50, 1048, fc, paint(C(0, 0, 0, 0.5 * a), blur=4))
    cv.drawString(COPY, 50, 1048, fc, paint(C(1, 1, 1, 0.62 * a)))
    # right panel footer: progress
    y = 1022
    cv.drawLine(LYR_X, y, W - 80, y, paint(C(1, 1, 1, 0.12 * a), 2))
    cv.drawLine(LYR_X, y, LYR_X + (W - 80 - LYR_X) * min(1, t / DUR), y, paint(C(1.0, 0.75, 0.45, 0.7 * a), 2))
    fm = font(POPR, 14)
    mm = lambda s: f"{int(s // 60)}:{int(s % 60):02d}"
    cv.drawString(mm(t), LYR_X, y + 24, fm, paint(C(1, 1, 1, 0.5 * a)))
    e = mm(DUR); cv.drawString(e, W - 80 - fm.measureText(e), y + 24, fm, paint(C(1, 1, 1, 0.5 * a)))

# ---------------------------------------------------------------- frame
class Renderer:
    def __init__(self):
        bg = build_background()
        self.bg = to_skimage(bg)
        # right panel: blurred, darkened mirror of scene
        im = Image.fromarray((bg * 255).astype(np.uint8)).transpose(Image.FLIP_LEFT_RIGHT).filter(ImageFilter.GaussianBlur(40))
        rp = np.asarray(im).astype(np.float32) / 255
        yy = np.linspace(0, 1, H)[:, None, None]
        rp = rp * (0.30 - 0.08 * yy) + np.array([0.02, 0.02, 0.05]) * 0.5
        self.rp = to_skimage(rp)
        self.fog1 = to_skimage(np.ones((H, LW * 2, 3)) * np.array([0.80, 0.72, 0.74]), build_fog(71, LW * 2, H, 0.5) * smooth(430, 640, np.mgrid[0:H, 0:LW * 2][0].astype(np.float32)) * smooth(1080, 820, np.mgrid[0:H, 0:LW * 2][0].astype(np.float32)))
        self.fog2 = to_skimage(np.ones((H, LW * 2, 3)) * np.array([0.98, 0.86, 0.78]), build_fog(72, LW * 2, H, 0.30) * smooth(300, 420, np.mgrid[0:H, 0:LW * 2][0].astype(np.float32)) * smooth(760, 520, np.mgrid[0:H, 0:LW * 2][0].astype(np.float32)))
        self.fog3 = to_skimage(np.ones((H, LW * 2, 3)) * np.array([0.95, 0.85, 0.78]), build_fog(73, LW * 2, H, 0.22) * smooth(780, 1080, np.mgrid[0:H, 0:LW * 2][0].astype(np.float32)))
        g = np.random.default_rng(3)
        self.grain = [to_skimage(np.ones((H // 2, W // 2, 3)) * 0.5, (g.random((H // 2, W // 2)) * 0.05).astype(np.float32)) for _ in range(4)]
        self.surf = skia.Surface(W, H)
        self.samp = skia.SamplingOptions(skia.FilterMode.kLinear)

    def frame(self, t):
        cv = self.surf.getCanvas()
        cv.clear(skia.Color4f(0, 0, 0, 1))
        cam = (2.5 * math.sin(t * 0.37) + 1.2 * math.sin(t * 0.91), 1.8 * math.sin(t * 0.29 + 1) + 0.8 * math.sin(t * 1.1))
        # left panel
        cv.save(); cv.clipRect(skia.Rect.MakeWH(LW, H))
        cv.save(); cv.translate(cam[0] * 0.4 - 6, cam[1] * 0.4 - 6); cv.scale(1.0125, 1.0125)
        cv.drawImage(self.bg, 0, 0, self.samp)
        cv.restore()
        for img, spd, a in ((self.fog2, 5.0, 1.0), (self.fog1, 9.0, 1.0)):
            off = -((t * spd) % LW)
            p = skia.Paint(); p.setAlphaf(a)
            cv.drawImage(img, off + cam[0] * 0.6, cam[1] * 0.6, self.samp, p)
        draw_birds(cv, t, cam)
        draw_bridge(cv, t, cam)
        off = -((t * 16.0) % LW)
        cv.drawImage(self.fog3, off + cam[0], 0, self.samp)
        # warm light leak / sun flicker
        fl = 0.06 + 0.03 * math.sin(t * 0.7)
        p = skia.Paint(); p.setShader(skia.GradientShader.MakeRadial(skia.Point(590, 318), 520,
            [skia.Color4f(1, 0.75, 0.45, fl).toColor(), skia.Color4f(1, 0.75, 0.45, 0).toColor()]))
        p.setBlendMode(skia.BlendMode.kScreen)
        cv.drawRect(skia.Rect.MakeWH(LW, H), p)
        cv.restore()
        # right panel
        cv.drawImage(self.rp, LW, 0, self.samp)
        # divider
        p = skia.Paint(); p.setShader(skia.GradientShader.MakeLinear([skia.Point(LW - 30, 0), skia.Point(LW, 0)],
            [skia.Color4f(0, 0, 0, 0).toColor(), skia.Color4f(0, 0, 0, 0.45).toColor()]))
        cv.drawRect(skia.Rect.MakeLTRB(LW - 30, 0, LW, H), p)
        p = skia.Paint(AntiAlias=True); p.setShader(skia.GradientShader.MakeLinear([skia.Point(0, 0), skia.Point(0, H)],
            [skia.Color4f(1, 0.75, 0.45, 0).toColor(), skia.Color4f(1, 0.75, 0.45, 0.65).toColor(), skia.Color4f(1, 0.75, 0.45, 0).toColor()]))
        cv.drawRect(skia.Rect.MakeLTRB(LW - 1, 0, LW + 1, H), p)
        draw_title_card(cv, t)
        draw_lyrics(cv, t)
        draw_branding(cv, t)
        # grain
        gp = skia.Paint(); gp.setBlendMode(skia.BlendMode.kOverlay)
        cv.save(); cv.scale(2, 2); cv.drawImage(self.grain[int(t * FPS) % 4], 0, 0, skia.SamplingOptions(), gp); cv.restore()
        # global fade in/out
        fade = min(ease(t / 1.5), 1 - ease((t - (DUR - 2.5)) / 2.4))
        if fade < 1:
            cv.drawRect(skia.Rect.MakeWH(W, H), paint(C(0, 0, 0, 1 - fade)))
        return self.surf

def main():
    mode = sys.argv[1]
    R = Renderer()
    if mode == "still":
        for ts in sys.argv[3:]:
            t = float(ts)
            img = R.frame(t).makeImageSnapshot()
            img.save(f"{sys.argv[2]}_{int(t*10):05d}.png", skia.kPNG)
    else:
        f0, f1, out = int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
        enc = encoder(out, W, H, FPS)
        for fi in range(f0, f1):
            s = R.frame(fi / FPS)
            arr = s.makeImageSnapshot().toarray(colorType=skia.kRGBA_8888_ColorType)
            enc.stdin.write(arr.tobytes())
        enc.stdin.close(); enc.wait()

if __name__ == "__main__":
    main()
