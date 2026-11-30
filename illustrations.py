"""
illustrations.py - animated, content-aware illustrations drawn with Pillow only (no downloads).

Every motif is a function  motif(S, t, dur, reveal, theme, spec)  that draws one frame on a stage
with a fixed design size of 1000 x 540 units.
    S       Stage helper (rect / circle / line / poly / text ... in design units)
    t       seconds since this motif started
    dur     how long this motif stays on screen
    reveal  list of times (seconds after motif start) at which its items appear (synced to narration)
    theme   {"accent": (r,g,b), "palette": [...]}
    spec    the dict from the script JSON ("type", "items", "label", ...)
"""
from __future__ import annotations

import math
import random
from typing import Callable, Dict, List

DESIGN_W, DESIGN_H = 1000, 540
WHITE = (255, 255, 255)
INK = (16, 20, 34)
SKIN = (150, 98, 62)
HAIR = (28, 22, 20)


# ------------------------------------------------------------------ small helpers
def clamp01(x):
    return 0.0 if x < 0 else 1.0 if x > 1 else x


def smooth(x):
    x = clamp01(x)
    return x * x * (3 - 2 * x)


def ease_out(x):
    return 1 - (1 - clamp01(x)) ** 3


def back(x):
    x = clamp01(x)
    c1 = 1.70158
    return 1 + (c1 + 1) * (x - 1) ** 3 + c1 * (x - 1) ** 2


def C(rgb, a=1.0):
    return (int(rgb[0]), int(rgb[1]), int(rgb[2]), int(255 * max(0.0, min(1.0, a))))


def mix(a, b, k):
    return tuple(int(a[i] + (b[i] - a[i]) * k) for i in range(3))


def appear(t, t0, d=0.5):
    """(scale with overshoot, alpha) for an item that pops in at time t0."""
    x = (t - t0) / d
    return back(x), clamp01(x * 2.5)


class Stage:
    """Drawing helper. All coordinates are design units (1000 x 540)."""

    def __init__(self, draw, k, font_loader):
        self.d, self.k, self._fl = draw, k, font_loader

    def font(self, size):
        return self._fl(max(6, int(size * self.k)))

    def tw(self, text, size):
        return self.d.textlength(text, font=self.font(size)) / self.k

    def wrap(self, text, size, maxw):
        lines, cur = [], ""
        for w in text.split():
            trial = (cur + " " + w).strip()
            if self.tw(trial, size) <= maxw or not cur:
                cur = trial
            else:
                lines.append(cur)
                cur = w
        if cur:
            lines.append(cur)
        return lines or [""]

    def rect(self, x0, y0, x1, y1, fill=None, outline=None, w=1.5, r=0):
        k = self.k
        box = [x0 * k, y0 * k, x1 * k, y1 * k]
        if x1 < x0 or y1 < y0:
            return
        if r > 0:
            self.d.rounded_rectangle(box, radius=r * k, fill=fill, outline=outline, width=max(1, int(w * k)))
        else:
            self.d.rectangle(box, fill=fill, outline=outline, width=max(1, int(w * k)))

    def circle(self, cx, cy, r, fill=None, outline=None, w=1.5):
        self.ellipse(cx, cy, r, r, fill, outline, w)

    def ellipse(self, cx, cy, rx, ry, fill=None, outline=None, w=1.5):
        k = self.k
        if rx <= 0 or ry <= 0:
            return
        self.d.ellipse([(cx - rx) * k, (cy - ry) * k, (cx + rx) * k, (cy + ry) * k],
                       fill=fill, outline=outline, width=max(1, int(w * k)))

    def line(self, pts, fill, w=2):
        k = self.k
        self.d.line([(x * k, y * k) for x, y in pts], fill=fill, width=max(1, int(w * k)), joint="curve")

    def poly(self, pts, fill=None, outline=None, w=1.5):
        k = self.k
        p = [(x * k, y * k) for x, y in pts]
        if fill is not None:
            self.d.polygon(p, fill=fill)
        if outline is not None:
            self.d.line(p + [p[0]], fill=outline, width=max(1, int(w * k)), joint="curve")

    def arc(self, cx, cy, r, a0, a1, fill, w=2):
        k = self.k
        self.d.arc([(cx - r) * k, (cy - r) * k, (cx + r) * k, (cy + r) * k], a0, a1,
                   fill=fill, width=max(1, int(w * k)))

    def text(self, x, y, s, size, fill, anchor="mm"):
        self.d.text((x * self.k, y * self.k), s, font=self.font(size), fill=fill, anchor=anchor)

    def panel(self, x0, y0, x1, y1, a=0.55, accent=None, r=18):
        self.rect(x0, y0, x1, y1, fill=C((14, 18, 32), a), outline=C(accent or WHITE, 0.35), w=1.5, r=r)


# ------------------------------------------------------------------ icons
def icon(S, name, cx, cy, r, col, a=1.0, t=0.0):
    c, f = C(col, a), r / 50.0
    soft = C(col, a * 0.25)
    w = max(1.5, 4.0 * f)
    ink = C(INK, a)

    def P(x, y):
        return (cx + x * f, cy + y * f)

    if name == "book":
        S.poly([P(-44, -26), P(-4, -18), P(-4, 30), P(-44, 22)], fill=soft, outline=c, w=w)
        S.poly([P(44, -26), P(4, -18), P(4, 30), P(44, 22)], fill=soft, outline=c, w=w)
        for i in range(3):
            S.line([P(-36, -8 + i * 9), P(-12, -4 + i * 9)], C(col, a * 0.7), w * 0.6)
            S.line([P(36, -8 + i * 9), P(12, -4 + i * 9)], C(col, a * 0.7), w * 0.6)
    elif name == "translate":
        S.rect(*P(-46, -36), *P(8, 6), fill=soft, outline=c, w=w, r=9 * f)
        S.rect(*P(-8, -4), *P(46, 38), fill=C(col, a * 0.5), outline=c, w=w, r=9 * f)
        S.text(*P(-19, -15), "Hi", 26 * f, c)
        S.text(*P(19, 17), "Hola", 21 * f, C(WHITE, a))
    elif name == "health":
        S.rect(*P(-13, -42), *P(13, 42), fill=c, r=5 * f)
        S.rect(*P(-42, -13), *P(42, 13), fill=c, r=5 * f)
        S.line([P(-34, 0), P(-14, 0), P(-8, -15), P(1, 17), P(9, -8), P(15, 0), P(34, 0)], ink, w * 0.7)
    elif name == "farm":
        S.circle(*P(22, -24), 17 * f, fill=C((255, 214, 102), a))
        for i in range(8):
            an = i * math.pi / 4 + t * 0.6
            S.line([P(22 + math.cos(an) * 22, -24 + math.sin(an) * 22), P(22 + math.cos(an) * 29, -24 + math.sin(an) * 29)],
                   C((255, 214, 102), a * 0.8), w * 0.6)
        S.line([P(-44, 40), P(44, 40)], c, w)
        S.line([P(-12, 40), P(-12, 0)], c, w)
        S.poly([P(-12, 6), P(-38, -4), P(-32, -22), P(-12, -6)], fill=c)
        S.poly([P(-12, -4), P(10, -14), P(14, -32), P(-12, -16)], fill=c)
    elif name == "chart":
        for i, (x0, y0) in enumerate([(-36, 6), (-10, -12), (16, -32)]):
            S.rect(*P(x0, y0), *P(x0 + 20, 40), fill=C(col, a * (0.55 + 0.2 * i)), r=3 * f)
        S.line([P(-40, 0), P(-12, -20), P(10, -8), P(38, -40)], c, w * 0.8)
    elif name == "lock":
        S.arc(*P(0, -4), 20 * f, 180, 360, c, w * 1.6)
        S.line([P(-20, -4), P(-20, 4)], c, w * 1.6)
        S.line([P(20, -4), P(20, 4)], c, w * 1.6)
        S.rect(*P(-31, 2), *P(31, 42), fill=c, r=7 * f)
        S.circle(*P(0, 18), 6 * f, fill=ink)
        S.rect(*P(-2.5, 20), *P(2.5, 32), fill=ink)
    elif name == "robot":
        S.line([P(0, -20), P(0, -38)], c, w)
        S.circle(*P(0, -40), 5 * f, fill=c)
        S.rect(*P(-34, -20), *P(34, 32), fill=soft, outline=c, w=w, r=11 * f)
        blink = 0.15 if (t * 0.8) % 3 < 0.12 else 1.0
        S.ellipse(*P(-14, 2), 7 * f, 7 * f * blink, fill=c)
        S.ellipse(*P(14, 2), 7 * f, 7 * f * blink, fill=c)
        S.line([P(-14, 20), P(14, 20)], c, w * 0.8)
        S.rect(*P(-42, -2), *P(-34, 14), fill=c, r=2 * f)
        S.rect(*P(34, -2), *P(42, 14), fill=c, r=2 * f)
    elif name == "bulb":
        S.circle(*P(0, -8), 28 * f, fill=soft, outline=c, w=w)
        S.rect(*P(-12, 20), *P(12, 28), fill=c, r=2 * f)
        S.rect(*P(-9, 30), *P(9, 36), fill=c, r=2 * f)
        for i in range(7):
            an = math.pi * (1.15 + i * 0.12 * 1.0)
            rr = 36 + 4 * math.sin(t * 4 + i)
            S.line([P(math.cos(an) * 36, -8 + math.sin(an) * 36), P(math.cos(an) * (rr + 8), -8 + math.sin(an) * (rr + 8))],
                   C(col, a * 0.8), w * 0.6)
    elif name == "globe":
        S.circle(*P(0, 0), 40 * f, fill=soft, outline=c, w=w)
        S.ellipse(*P(0, 0), 16 * f, 40 * f, outline=c, w=w * 0.7)
        S.line([P(-40, 0), P(40, 0)], c, w * 0.7)
        S.line([P(-34, -20), P(34, -20)], C(col, a * 0.6), w * 0.6)
        S.line([P(-34, 20), P(34, 20)], C(col, a * 0.6), w * 0.6)
    elif name == "people":
        for hx, hy, hr in [(-27, -20, 10), (0, -28, 12), (27, -20, 10)]:
            S.circle(*P(hx, hy), hr * f, fill=c)
        S.rect(*P(-40, -4), *P(-14, 34), fill=C(col, a * 0.75), r=10 * f)
        S.rect(*P(14, -4), *P(40, 34), fill=C(col, a * 0.75), r=10 * f)
        S.rect(*P(-15, -10), *P(15, 38), fill=c, r=11 * f)
    elif name == "phone":
        S.rect(*P(-23, -42), *P(23, 42), fill=soft, outline=c, w=w, r=9 * f)
        S.rect(*P(-17, -33), *P(17, 27), fill=C(col, a * 0.4), r=3 * f)
        S.circle(*P(0, 35), 3 * f, fill=c)
    elif name == "warning":
        S.poly([P(0, -42), P(46, 34), P(-46, 34)], fill=c)
        S.rect(*P(-3.5, -14), *P(3.5, 10), fill=ink, r=2 * f)
        S.circle(*P(0, 21), 4 * f, fill=ink)
    elif name == "check":
        S.circle(*P(0, 0), 40 * f, fill=soft, outline=c, w=w)
        S.line([P(-18, 2), P(-6, 16), P(20, -14)], c, w * 1.8)
    elif name == "gear":
        pts = []
        for i in range(32):
            an = i * math.pi / 16 + t * 0.5
            rr = 42 if (i // 2) % 2 == 0 else 32
            pts.append(P(math.cos(an) * rr, math.sin(an) * rr))
        S.poly(pts, fill=c)
        S.circle(*P(0, 0), 14 * f, fill=ink)
    elif name == "flask":
        S.poly([P(-12, -42), P(12, -42), P(12, -12), P(38, 34), P(-38, 34), P(-12, -12)], fill=soft, outline=c, w=w)
        S.poly([P(-22, 10), P(22, 10), P(38, 34), P(-38, 34)], fill=C(col, a * 0.7))
        for i in range(3):
            by = 6 - ((t * 18 + i * 14) % 36)
            S.circle(*P(-8 + i * 9, by), 3 * f, fill=C(WHITE, a * 0.8))
    elif name == "scale":
        S.line([P(0, -36), P(0, 36)], c, w)
        S.line([P(-36, -24), P(36, -24)], c, w)
        S.line([P(-36, -24), P(-46, 2), P(-26, 2), P(-36, -24)], c, w * 0.7)
        S.line([P(36, -24), P(26, 2), P(46, 2), P(36, -24)], c, w * 0.7)
        S.line([P(-22, 38), P(22, 38)], c, w)
    elif name == "computer":
        S.rect(*P(-40, -34), *P(40, 16), fill=soft, outline=c, w=w, r=6 * f)
        S.rect(*P(-32, -26), *P(32, 8), fill=C(col, a * 0.35), r=3 * f)
        S.line([P(0, 16), P(0, 32)], c, w)
        S.line([P(-22, 34), P(22, 34)], c, w * 1.2)
    elif name == "eye":
        S.poly([P(-44, 0), P(-22, -22), P(0, -28), P(22, -22), P(44, 0), P(22, 22), P(0, 28), P(-22, 22)], fill=soft, outline=c, w=w)
        S.circle(*P(0, 0), 15 * f, fill=c)
        S.circle(*P(5, -4), 5 * f, fill=ink)
    elif name == "clock":
        S.circle(*P(0, 0), 40 * f, fill=soft, outline=c, w=w)
        S.line([P(0, 0), P(0, -24)], c, w)
        S.line([P(0, 0), P(math.sin(t * 2) * 18, -math.cos(t * 2) * 18)], c, w * 0.8)
        S.circle(*P(0, 0), 4 * f, fill=c)
    elif name == "code":
        S.text(*P(0, 0), "</>", 54 * f, c)
    else:
        S.circle(*P(0, 0), 36 * f, fill=soft, outline=c, w=w)
        S.circle(*P(0, 0), 10 * f, fill=c)


def figure(S, x, y, s, shirt, phase=0.0, bag=True, arms_up=0.0, pants=(40, 46, 78)):
    """Standing / walking student, feet at (x, y)."""
    sw = math.sin(phase) * 17 * s
    hipy = y - 44 * s
    S.line([(x, hipy), (x + sw, y - 3 * s)], C(pants), 10 * s)
    S.line([(x, hipy), (x - sw, y - 3 * s)], C(pants), 10 * s)
    S.ellipse(x + sw + 4 * s, y - 1 * s, 9 * s, 4.5 * s, fill=C((20, 20, 26)))
    S.ellipse(x - sw + 4 * s, y - 1 * s, 9 * s, 4.5 * s, fill=C((20, 20, 26)))
    if bag:
        S.rect(x - 27 * s, y - 84 * s, x - 9 * s, y - 50 * s, fill=C((224, 152, 40)), r=6 * s)
    S.rect(x - 14 * s, y - 88 * s, x + 14 * s, y - 40 * s, fill=C(shirt), r=9 * s)
    sh = (x, y - 82 * s)
    swing = math.sin(phase + math.pi) * 12 * s
    up = arms_up
    hand = (x + (10 + 22 * up) * s + swing * (1 - up), y - (52 + 52 * up) * s)
    S.line([sh, hand], C(shirt), 8 * s)
    S.circle(*hand, 4.5 * s, fill=C(SKIN))
    if up > 0.2:
        hand2 = (x - (10 + 22 * up) * s, y - (52 + 52 * up) * s)
        S.line([sh, hand2], C(shirt), 8 * s)
        S.circle(*hand2, 4.5 * s, fill=C(SKIN))
    S.circle(x, y - 103 * s, 15 * s, fill=C(HAIR))
    S.circle(x + 1.5 * s, y - 100 * s, 13.5 * s, fill=C(SKIN))
    S.circle(x + 6 * s, y - 102 * s, 1.8 * s, fill=C(INK))


def cloud(S, x, y, s, a):
    for dx, dy, r in [(-22, 4, 14), (0, -6, 20), (24, 2, 15), (6, 8, 14)]:
        S.circle(x + dx * s, y + dy * s, r * s, fill=C(WHITE, a))


def chip_label(S, spec, acc):
    label = spec.get("label")
    if label:
        w = S.tw(label, 24) + 36
        S.rect(24, 22, 24 + w, 62, fill=C(INK, 0.75), outline=C(acc, 0.8), w=1.5, r=20)
        S.text(24 + w / 2, 42, label, 24, C(WHITE))


def _items(spec):
    return spec.get("items") or []


def _rv(reveal, i, default=0.6):
    return reveal[i] if i < len(reveal) else default + i * 0.8


# ------------------------------------------------------------------ motifs
def m_school_walk(S, t, dur, rv, T, sp):
    acc = T["accent"]
    pal = T["palette"]
    S.circle(840, 110, 44, fill=C((255, 214, 102), 0.95))
    for i in range(14):
        an = i * 2 * math.pi / 14 + t * 0.25
        S.line([(840 + math.cos(an) * 56, 110 + math.sin(an) * 56), (840 + math.cos(an) * 74, 110 + math.sin(an) * 74)],
               C((255, 214, 102), 0.5), 3)
    for j, (cx, cy, sc) in enumerate([(120, 95, 1.2), (480, 60, 0.9), (700, 150, 0.7)]):
        cloud(S, (cx + t * (9 + 4 * j)) % 1160 - 80, cy, sc, 0.35)
    S.poly([(0, 380), (140, 318), (300, 372), (470, 300), (640, 372), (800, 320), (1000, 370), (1000, 540), (0, 540)],
           fill=C(mix(pal[1], INK, 0.35), 0.95))
    S.poly([(0, 430), (200, 385), (420, 425), (620, 392), (820, 430), (1000, 400), (1000, 540), (0, 540)],
           fill=C(mix(pal[1], (40, 110, 70), 0.55), 1))
    S.rect(0, 462, 1000, 540, fill=C(mix(pal[0], (120, 80, 50), 0.55), 1))
    S.poly([(0, 505), (1000, 470), (1000, 484), (0, 524)], fill=C((196, 150, 100), 0.9))
    # acacia trees
    for tx, ts in [(190, 1.0), (540, 0.8)]:
        S.line([(tx, 462), (tx, 400 - 10 * ts), (tx - 12 * ts, 380 - 10 * ts)], C((70, 46, 30)), 8 * ts)
        S.ellipse(tx - 6 * ts, 372 - 10 * ts, 62 * ts, 20 * ts, fill=C((54, 110, 60)))
        S.ellipse(tx + 20 * ts, 366 - 10 * ts, 40 * ts, 14 * ts, fill=C((70, 130, 70)))
    # school building
    S.rect(770, 380, 950, 470, fill=C((236, 226, 200)), r=3)
    S.poly([(755, 382), (860, 330), (965, 382)], fill=C((176, 70, 56)))
    S.rect(845, 420, 877, 470, fill=C((110, 70, 40)), r=3)
    for wx in (790, 905):
        S.rect(wx, 402, wx + 28, 428, fill=C((120, 180, 220)), outline=C((90, 70, 50)), w=2)
    S.line([(860, 330), (860, 284)], C((90, 70, 50)), 4)
    fl = [(860, 286), (900 + 5 * math.sin(t * 4), 292), (860, 306)]
    S.poly(fl, fill=C((220, 60, 50)))
    # the student walks toward the school, slowing down near the door
    p = ease_out(clamp01(t / max(4.0, dur * 0.95))) * 0.98
    x = 60 + p * 700
    bob = abs(math.sin(t * 7)) * 3
    S.ellipse(x, 497, 26, 6, fill=C((0, 0, 0), 0.25))
    figure(S, x, 495 - bob, 1.25, acc, phase=t * 7)
    if "crowd" in str(sp.get("label", "")).lower():
        pass
    chip_label(S, sp, acc)


def m_student_night(S, t, dur, rv, T, sp):
    acc = T["accent"]
    S.rect(0, 0, 1000, 540, fill=C((10, 12, 28), 0.7), r=18)
    # window with moon + twinkling stars
    S.rect(620, 50, 900, 270, fill=C((12, 20, 58)), outline=C((120, 96, 70)), w=8)
    S.line([(760, 50), (760, 270)], C((120, 96, 70)), 6)
    S.line([(620, 160), (900, 160)], C((120, 96, 70)), 6)
    S.circle(850, 100, 22, fill=C((250, 244, 210)))
    S.circle(860, 94, 20, fill=C((12, 20, 58)))
    rng = random.Random(5)
    for i in range(16):
        sx, sy = rng.uniform(634, 888), rng.uniform(64, 258)
        tw = 0.35 + 0.65 * abs(math.sin(t * 1.7 + i))
        S.circle(sx, sy, 1.8 + tw, fill=C(WHITE, tw))
    # wall clock (time is passing)
    S.circle(130, 110, 46, fill=C((236, 232, 220)), outline=C((90, 70, 50)), w=5)
    S.line([(130, 110), (130 + 26 * math.sin(t * 0.3), 110 - 26 * math.cos(t * 0.3))], C(INK), 4)
    S.line([(130, 110), (130 + 36 * math.sin(t * 3.6), 110 - 36 * math.cos(t * 3.6))], C((200, 50, 50)), 2.5)
    # desk
    S.rect(60, 392, 940, 414, fill=C((112, 76, 48)), r=4)
    S.rect(110, 414, 128, 520, fill=C((88, 58, 38)))
    S.rect(872, 414, 890, 520, fill=C((88, 58, 38)))
    # lamp + flickering light cone
    flick = 0.17 + 0.035 * math.sin(t * 9) + 0.02 * math.sin(t * 23)
    S.poly([(268, 290), (330, 290), (470, 392), (170, 392)], fill=C((255, 214, 120), flick * 0.8))
    S.rect(214, 380, 280, 392, fill=C((60, 60, 70)), r=3)
    S.line([(247, 380), (232, 316), (276, 282)], C((60, 60, 70)), 7)
    S.poly([(246, 264), (310, 272), (296, 304), (262, 300)], fill=C((240, 190, 70)))
    S.circle(280, 296, 9, fill=C((255, 240, 180), 0.95))
    # old textbook
    S.poly([(330, 392), (400, 372), (470, 392)], fill=C((236, 226, 200)))
    S.poly([(470, 392), (540, 372), (610, 392)], fill=C((228, 216, 186)))
    for i in range(4):
        S.line([(344 + i * 3, 388 - i * 4), (392, 376 - i * 3)], C((150, 130, 110), 0.7), 1.5)
    # student (tired, seen from the side, leaning over the book)
    S.rect(612, 300, 628, 372, fill=C((90, 60, 40)), r=5)            # chair back
    S.rect(556, 356, 632, 372, fill=C((90, 60, 40)), r=5)            # chair seat
    S.line([(590, 372), (590, 392)], C((90, 60, 40)), 8)
    S.line([(572, 340), (606, 350), (610, 440)], C((44, 50, 82)), 20)  # legs under the desk
    S.line([(568, 332), (528, 282)], C(acc, 0.95), 46)               # torso leaning forward
    sway = math.sin(t * 1.2) * 2.5
    S.line([(534, 296), (496, 350), (470, 380)], C(acc, 0.9), 15)    # arm to the book
    S.circle(468, 382, 8, fill=C(SKIN))
    S.circle(508 + sway, 246, 29, fill=C(HAIR))
    S.circle(502 + sway, 252, 26, fill=C(SKIN))
    S.line([(488 + sway, 248), (500 + sway, 252)], C(INK), 2.6)      # tired eye
    S.arc(496 + sway, 270, 8, 200, 340, C(INK), 2.4)
    # thought bubble: question + problem
    r0 = rv[0] if rv else 1.2
    sc, al = appear(t, r0, 0.6)
    if sc > 0.05:
        S.circle(430, 188, 5 * sc, fill=C(WHITE, 0.85 * al))
        S.circle(410, 164, 8 * sc, fill=C(WHITE, 0.85 * al))
        S.ellipse(330, 96, 130 * sc, 62 * sc, fill=C(WHITE, 0.92 * al))
        eq = sp.get("equation", "3x − 7 = 14")
        S.text(330, 84, eq, 32 * sc, C(INK, al))
        S.text(330, 124, "?", 40 * sc, C((210, 60, 60), al))
    for i in range(3):
        ph = ((t * 0.35) + i / 3.0) % 1.0
        if t > r0:
            S.text(560 + i * 34 + 8 * math.sin(ph * 6), 215 - ph * 130, "?", 30 + i * 6, C(WHITE, 0.8 * (1 - ph)))
    chip_label(S, sp, acc)


def m_neural_network(S, t, dur, rv, T, sp):
    acc = T["accent"]
    xs, counts = [170, 390, 610, 830], [3, 5, 5, 2]
    nodes = []
    for L, (x, n) in enumerate(zip(xs, counts)):
        top = 255 - (n - 1) * 36
        nodes.append([(x, top + i * 72) for i in range(n)])
    c_idx = 0
    for L in range(3):
        for a in nodes[L]:
            for b in nodes[L + 1]:
                S.line([a, b], C(WHITE, 0.13), 1.5)
                ph = (t * 0.55 + c_idx * 0.137) % 1.0
                px, py = a[0] + (b[0] - a[0]) * ph, a[1] + (b[1] - a[1]) * ph
                S.circle(px, py, 3.2, fill=C(acc, 0.9 * math.sin(ph * math.pi)))
                c_idx += 1
    for L, layer in enumerate(nodes):
        for j, (x, y) in enumerate(layer):
            g = 0.5 + 0.5 * math.sin(t * 2.6 - L * 1.3 + j * 0.9)
            S.circle(x, y, 24 + 4 * g, fill=C(acc, 0.10 + 0.14 * g))
            S.circle(x, y, 15, fill=C(mix(INK, acc, 0.25 + 0.6 * g)), outline=C(acc, 0.9), w=2)
    labels = _items(sp) or ["Data", "Learning", "Prediction"]
    lx = [xs[0], (xs[1] + xs[2]) / 2, xs[3]]
    for i, lab in enumerate(labels[:3]):
        sc, al = appear(t, _rv(rv, i, 0.5), 0.5)
        if al > 0:
            S.rect(lx[i] - 90, 462, lx[i] + 90, 506, fill=C(INK, 0.7 * al), outline=C(acc, 0.8 * al), w=1.5, r=22)
            S.text(lx[i], 484, str(lab), 26, C(WHITE, al))
    chip_label(S, sp, acc)


def _cards_layout(n):
    w = 200 if n <= 4 else 150
    gap = 28 if n <= 4 else 18
    total = n * w + (n - 1) * gap
    return w, gap, (1000 - total) / 2


def m_cards(S, t, dur, rv, T, sp):
    acc = T["accent"]
    items = _items(sp)
    n = max(1, len(items))
    w, gap, x0 = _cards_layout(n)
    h = 300
    for i, it in enumerate(items):
        if isinstance(it, str):
            it = {"label": it, "icon": "bulb"}
        sc, al = appear(t, _rv(rv, i), 0.55)
        if sc < 0.03:
            continue
        cx = x0 + i * (w + gap) + w / 2
        cy = 270 + math.sin(t * 1.8 + i) * 4 * clamp01(t - _rv(rv, i) - 0.5)
        col = it.get("color") or acc
        S.rect(cx - w / 2 * sc, cy - h / 2 * sc, cx + w / 2 * sc, cy + h / 2 * sc,
               fill=C((255, 255, 255), 0.10 * al + 0.04), outline=C(col, 0.85 * al), w=2, r=22 * sc)
        S.circle(cx, cy - 56 * sc, 62 * sc, fill=C(col, 0.16 * al))
        S.circle(cx, cy - 56 * sc, 62 * sc + 5 * math.sin(t * 2 + i) * clamp01(sc), outline=C(col, 0.25 * al), w=2)
        icon(S, it.get("icon", "bulb"), cx, cy - 56 * sc, 46 * sc, col, al, t)
        lab = str(it.get("label", ""))
        for li, line in enumerate(S.wrap(lab, 28 * sc, w - 24)[:3]):
            S.text(cx, cy + 62 * sc + li * 32 * sc, line, 28 * sc, C(WHITE, al))
    chip_label(S, sp, acc)


def m_flow(S, t, dur, rv, T, sp):
    acc = T["accent"]
    items = _items(sp) or ["Data", "Learning", "Prediction"]
    n = len(items)
    bw = min(200, (900 - (n - 1) * 90) / n)
    gap = (900 - n * bw) / max(1, n - 1) if n > 1 else 0
    x0 = 50 if n > 1 else (1000 - bw) / 2
    cy = 270
    for i, it in enumerate(items):
        if isinstance(it, str):
            it = {"label": it}
        cx = x0 + i * (bw + gap) + bw / 2
        if i < n - 1:
            sc2, al2 = appear(t, _rv(rv, i + 1) - 0.4, 0.4)
            ax0, ax1 = cx + bw / 2 + 8, cx + bw / 2 + gap - 8
            if al2 > 0:
                S.line([(ax0, cy), (ax1, cy)], C(acc, 0.6 * al2), 4)
                S.poly([(ax1 + 10, cy), (ax1 - 6, cy - 10), (ax1 - 6, cy + 10)], fill=C(acc, 0.8 * al2))
                ph = (t * 0.9 + i * 0.3) % 1.0
                S.circle(ax0 + (ax1 - ax0) * ph, cy, 5, fill=C(WHITE, 0.9 * al2))
        sc, al = appear(t, _rv(rv, i), 0.5)
        if sc < 0.03:
            continue
        last = i == n - 1
        S.rect(cx - bw / 2 * sc, cy - 90 * sc, cx + bw / 2 * sc, cy + 90 * sc,
               fill=C(acc if last else (255, 255, 255), (0.30 if last else 0.10) * al),
               outline=C(acc, 0.9 * al), w=2.5, r=22 * sc)
        S.circle(cx, cy - 34 * sc, 14 * sc, fill=C(acc, al))
        if it.get("icon"):
            icon(S, it["icon"], cx, cy - 34 * sc, 34 * sc, WHITE, al, t)
        else:
            S.text(cx, cy - 34 * sc, str(i + 1), 20 * sc, C(INK, al))
        for li, line in enumerate(S.wrap(str(it.get("label", "")), 30 * sc, bw - 20)[:3]):
            S.text(cx, cy + 20 * sc + li * 34 * sc, line, 30 * sc, C(WHITE, al))
    chip_label(S, sp, acc)


def _bust(S, x, y, s, mood, acc, t):
    """Student head & shoulders. mood: 0 confused, 1 happy."""
    S.ellipse(x, y + 130 * s, 78 * s, 64 * s, fill=C(acc, 0.95))
    S.circle(x, y - 6 * s, 58 * s, fill=C(HAIR))
    S.circle(x, y, 52 * s, fill=C(SKIN))
    ey = y - 6 * s
    for dx in (-18, 18):
        S.circle(x + dx * s, ey, 5 * s, fill=C(INK))
    if mood > 0.5:
        S.arc(x, y + 10 * s, 24 * s, 20, 160, C(INK), 4 * s)
        for dx in (-30, 30):
            S.circle(x + dx * s, y + 14 * s, 8 * s, fill=C((220, 120, 90), 0.35))
    else:
        S.line([(x - 14 * s, y + 30 * s), (x - 4 * s, y + 25 * s), (x + 6 * s, y + 31 * s), (x + 15 * s, y + 26 * s)], C(INK), 3.5 * s)
        S.text(x + 62 * s, y - 62 * s + math.sin(t * 3) * 3, "?", 46 * s, C(WHITE, 0.9))


def m_chat(S, t, dur, rv, T, sp):
    acc = T["accent"]
    msgs = [m if isinstance(m, (list, tuple)) else ("ai", str(m)) for m in _items(sp)] or \
           [("user", "Can you help me?"), ("ai", "Of course! Let's start together.")]
    first_ai = next((i for i, m in enumerate(msgs) if m[0] == "ai"), 0)
    mood = 1.0 if t >= _rv(rv, first_ai) else 0.0
    _bust(S, 150, 190, 1.25, mood, acc, t)
    S.text(150, 492, sp.get("name", "Student"), 26, C(WHITE, 0.9))
    S.rect(330, 26, 970, 514, fill=C((18, 22, 38), 0.96), outline=C(acc, 0.8), w=2.5, r=26)
    S.rect(330, 26, 970, 92, fill=C(acc, 0.22), r=26)
    S.circle(372, 60, 20, fill=C(acc))
    icon(S, "robot", 372, 61, 17, INK, 1.0, t)
    S.text(406, 60, sp.get("title", "AI Learning Assistant"), 27, C(WHITE), anchor="lm")
    S.circle(932, 60, 6, fill=C((90, 220, 120)))
    # layout all visible messages
    fs, maxw = 25, 400
    blocks = []
    for i, (role, text) in enumerate(msgs):
        r0 = _rv(rv, i)
        typing = role == "ai" and (r0 - 0.9) <= t < r0
        shown = t >= r0
        if not (shown or typing):
            continue
        if typing:
            blocks.append((role, None, 52, r0))
        else:
            lines = S.wrap(str(text), fs, maxw)
            blocks.append((role, lines, 26 + len(lines) * 33, r0))
    total = sum(b[2] + 14 for b in blocks)
    y = 108 - max(0, total - 392)
    for role, lines, bh, r0 in blocks:
        al = clamp01((t - (r0 if lines else r0 - 0.9)) / 0.3)
        if y + bh < 96 or y > 510:
            y += bh + 14
            continue
        is_user = role == "user"
        if lines is None:
            bx0, bx1 = 352, 440
        else:
            tw = max(S.tw(l, fs) for l in lines) + 36
            bx0, bx1 = (948 - tw, 948) if is_user else (352, 352 + tw)
        fill = C(acc, 0.95 * al) if is_user else C((255, 255, 255), 0.14 * al)
        S.rect(bx0, y, bx1, y + bh, fill=fill, r=20)
        if lines is None:
            for d in range(3):
                S.circle(380 + d * 22, y + 26 - abs(math.sin(t * 7 + d * 0.8)) * 7, 5, fill=C(WHITE, 0.85))
        else:
            for li, l in enumerate(lines):
                S.text(bx0 + 18, y + 31 + li * 33, l, fs, C(INK if is_user else WHITE, al), anchor="lm")
        y += bh + 14


def m_access_bridge(S, t, dur, rv, T, sp):
    acc = T["accent"]
    pal = T["palette"]
    S.rect(0, 440, 1000, 540, fill=C(mix(pal[0], (60, 90, 60), 0.5), 0.9))
    S.line([(0, 440), (1000, 440)], C(WHITE, 0.15), 2)
    # village (left)
    s1, a1 = appear(t, 0.2, 0.6)
    S.poly([(70, 440), (70, 380), (150, 330), (230, 380), (230, 440)], fill=C((196, 150, 100), a1))
    S.poly([(55, 384), (150, 318), (245, 384)], fill=C((150, 100, 60), a1))
    S.rect(130, 396, 170, 440, fill=C((90, 60, 40), a1), r=3)
    S.line([(300, 440), (300, 395)], C((70, 46, 30), a1), 8)
    S.ellipse(300, 388, 52, 17, fill=C((54, 110, 60), a1))
    S.text(150, 500, sp.get("left", "Village school"), 28, C(WHITE, a1))
    # city (right)
    s2, a2 = appear(t, 0.5, 0.6)
    for bx, bh_, bw_ in [(740, 150, 60), (806, 230, 70), (882, 120, 56), (940, 180, 46)]:
        S.rect(bx, 440 - bh_, bx + bw_, 440, fill=C((60, 72, 110), a2), outline=C((150, 170, 220), 0.5 * a2), w=1.5)
        for wy in range(int(440 - bh_ + 14), 430, 26):
            for wx in range(int(bx + 9), int(bx + bw_ - 12), 18):
                S.rect(wx, wy, wx + 8, wy + 12, fill=C((255, 224, 140), a2 * (0.4 + 0.5 * ((wx + wy) % 3 == 0))))
    S.text(840, 500, sp.get("right", "Big city"), 28, C(WHITE, a2))
    # AI badge
    cx, cy = 500, 130
    pulse = 0.5 + 0.5 * math.sin(t * 2.4)
    for k in range(3):
        S.circle(cx, cy, 60 + k * 18 + pulse * 6, outline=C(acc, 0.35 - 0.1 * k), w=2)
    S.circle(cx, cy, 56, fill=C(acc, 0.95))
    S.text(cx, cy + 2, "AI", 50, C(INK))
    for i, (tx, ty) in enumerate([(150, 330), (840, 260)]):
        sc, al = appear(t, _rv(rv, i), 0.4)
        if al <= 0:
            continue
        S.line([(cx, cy + 56), (tx, ty)], C(acc, 0.55 * al), 3)
        for d in range(3):
            ph = (t * 0.7 + d / 3.0) % 1.0
            S.circle(cx + (tx - cx) * ph, cy + 56 + (ty - cy - 56) * ph, 5, fill=C(WHITE, 0.9 * al))
    sc, al = appear(t, _rv(rv, 2), 0.5)
    if al > 0:
        txt = sp.get("caption", "Same opportunity for everyone")
        wd = S.tw(txt, 28) + 56
        S.rect(500 - wd / 2 * sc, 468 - 26 * sc, 500 + wd / 2 * sc, 468 + 26 * sc, fill=C(INK, 0.9 * al), outline=C(acc, al), w=2, r=26)
        S.text(500, 468, txt, 28 * sc, C(WHITE, al))
    chip_label(S, sp, acc)


def m_bigtext(S, t, dur, rv, T, sp):
    acc = T["accent"]
    items = _items(sp)
    n = len(items)
    wm = sp.get("watermark")
    if wm:
        S.text(500, 270, wm, 420, C(acc, 0.05 + 0.015 * math.sin(t * 1.5)))
    size = 54 if n <= 3 else 46
    blocks = []
    for i, it in enumerate(items):
        if isinstance(it, str):
            it = {"text": it}
        blocks.append((it, S.wrap(str(it["text"]), size, 860)))
    total = sum(len(b[1]) * (size * 1.25) + 30 for b in blocks)
    y = 270 - total / 2
    shown = [i for i in range(n) if t >= _rv(rv, i, 0.3)]
    latest = shown[-1] if shown else -1
    for i, (it, lines) in enumerate(blocks):
        h = len(lines) * size * 1.25
        r0 = _rv(rv, i, 0.3)
        sc, al = appear(t, r0, 0.5)
        if al > 0:
            col = it.get("color")
            col = tuple(col) if col else (WHITE if i != latest else acc)
            if it.get("accent"):
                col = acc
            dim = 1.0 if i == latest or latest == n - 1 else 0.6
            for li, line in enumerate(lines):
                S.text(500, y + li * size * 1.25 + size * 0.62 + (1 - ease_out((t - r0) / 0.5)) * 24,
                       line, size * min(1.0, 0.85 + 0.15 * sc), C(col, al * dim))
            if i == latest:
                wline = max(S.tw(l, size) for l in lines)
                S.rect(500 - wline / 2, y + h + 2, 500 - wline / 2 + wline * ease_out((t - r0 - 0.2) / 0.6), y + h + 7,
                       fill=C(acc, 0.9), r=3)
        y += h + 30
    chip_label(S, sp, acc)


def m_balance(S, t, dur, rv, T, sp):
    acc = T["accent"]
    r0 = _rv(rv, 0, 2.0)
    bal = smooth((t - r0) / 1.6)
    ang = math.radians((16 * (1 - bal)) * (1 if sp.get("tilt", "ai") == "ai" else -1) + 2.0 * math.sin(t * 1.4) * (1 - bal * 0.7))
    px, py = 500, 170
    S.poly([(px, py), (px - 34, 470), (px + 34, 470)], fill=C((255, 255, 255), 0.18), outline=C(WHITE, 0.5))
    S.rect(px - 120, 470, px + 120, 488, fill=C((255, 255, 255), 0.3), r=6)
    L = 300
    lx, ly = px - L * math.cos(ang), py - L * math.sin(ang)
    rx, ry = px + L * math.cos(ang), py + L * math.sin(ang)
    S.line([(lx, ly), (rx, ry)], C(WHITE, 0.95), 10)
    S.circle(px, py, 16, fill=C(acc))
    labels = _items(sp) or ["Human judgment", "AI"]
    icons = ["people", "robot"]
    for (x, y), lab, ic, i in [((lx, ly), labels[0], icons[0], 0), ((rx, ry), labels[1], icons[1], 1)]:
        S.line([(x, y), (x - 70, y + 120)], C(WHITE, 0.6), 2.5)
        S.line([(x, y), (x + 70, y + 120)], C(WHITE, 0.6), 2.5)
        S.poly([(x - 82, y + 120), (x + 82, y + 120), (x + 60, y + 150), (x - 60, y + 150)], fill=C(acc, 0.35), outline=C(acc, 0.95), w=2.5)
        icon(S, ic, x, y + 78, 34, WHITE, 1.0, t)
        S.text(x, y + 178, str(lab), 28, C(WHITE))
    sc, al = appear(t, _rv(rv, 1, r0 + 1.8), 0.6)
    if al > 0:
        txt = sp.get("caption", "Human + AI = Responsible progress")
        wd = S.tw(txt, 30) + 56
        S.rect(500 - wd / 2 * sc, 50 - 26 * sc, 500 + wd / 2 * sc, 50 + 26 * sc, fill=C(INK, 0.85 * al), outline=C(acc, al), w=2, r=26)
        S.text(500, 50, txt, 30 * sc, C(WHITE, al))


def m_future(S, t, dur, rv, T, sp):
    acc = T["accent"]
    pal = T["palette"]
    horizon = 400
    rise = ease_out(clamp01(t / 4.5))
    sy = 470 - 250 * rise
    for k in range(4):
        S.circle(500, sy, 120 + k * 36 + 6 * math.sin(t * 1.6 + k), fill=C((255, 170, 70), 0.07))
    S.circle(500, sy, 66, fill=C((255, 214, 102), 0.95))
    for i in range(18):
        an = i * 2 * math.pi / 18 + t * 0.15
        S.line([(500 + math.cos(an) * 84, sy + math.sin(an) * 84), (500 + math.cos(an) * 112, sy + math.sin(an) * 112)],
               C((255, 214, 102), 0.35), 3)
    S.poly([(0, horizon + 20), (220, horizon - 20), (500, horizon + 10), (780, horizon - 30), (1000, horizon + 10), (1000, 540), (0, 540)],
           fill=C(mix(pal[1], (30, 90, 60), 0.6), 1))
    S.rect(0, horizon + 60, 1000, 540, fill=C(mix(pal[0], (30, 70, 50), 0.5), 1))
    figure(S, 500, 480, 2.1, acc, phase=0.0, bag=True, arms_up=0.9 + 0.1 * math.sin(t * 2))
    items = _items(sp)
    pos = [(170, 190), (340, 110), (660, 110), (830, 190)]
    for i, it in enumerate(items[:4]):
        if isinstance(it, str):
            it = {"label": it, "icon": "bulb"}
        sc, al = appear(t, _rv(rv, i), 0.55)
        if sc < 0.03:
            continue
        x, y = pos[i]
        y += math.sin(t * 1.7 + i * 1.3) * 7
        S.circle(x, y, 62 * sc, fill=C(INK, 0.78 * al), outline=C(acc, 0.9 * al), w=2.5)
        icon(S, it.get("icon", "bulb"), x, y, 40 * sc, acc, al, t)
        S.text(x, y + 88 * sc, str(it.get("label", "")), 28 * sc, C(WHITE, al))
    chip_label(S, sp, acc)


def m_keywords(S, t, dur, rv, T, sp):
    acc = T["accent"]
    items = [str(i if isinstance(i, str) else i.get("label", "")) for i in _items(sp)][:6]
    n = len(items)
    if n == 0:
        return
    rows = 1 if n <= 3 else 2
    per = math.ceil(n / rows)
    for i, word in enumerate(items):
        row, col = divmod(i, per)
        cnt = min(per, n - row * per)
        sc, al = appear(t, _rv(rv, i, 0.4), 0.5)
        if sc < 0.03:
            continue
        wd = S.tw(word.title(), 38) + 70
        slot = 1000 / (cnt + 0)
        x = slot * (col + 0.5)
        y = (270 if rows == 1 else 190 + row * 160) + math.sin(t * 1.5 + i * 1.1) * 8
        S.rect(x - wd / 2 * sc, y - 36 * sc, x + wd / 2 * sc, y + 36 * sc, fill=C(acc, 0.18 * al + 0.05),
               outline=C(acc, 0.9 * al), w=2.5, r=36 * sc)
        S.circle(x - wd / 2 * sc + 30 * sc, y, 7 * sc, fill=C(acc, al))
        S.text(x + 12 * sc, y + 1, word.title(), 38 * sc, C(WHITE, al))


MOTIFS: Dict[str, Callable] = {
    "school_walk": m_school_walk,
    "student_night": m_student_night,
    "neural_network": m_neural_network,
    "cards": m_cards,
    "flow": m_flow,
    "chat": m_chat,
    "access_bridge": m_access_bridge,
    "bigtext": m_bigtext,
    "balance": m_balance,
    "future": m_future,
    "keywords": m_keywords,
}

MOTIF_HELP = """Available visual types and their "items":
 school_walk, student_night        (no items; optional "label", "equation")
 neural_network                    items: up to 3 labels, e.g. ["Data","Learning","Prediction"]
 cards                             items: [{"icon":"book","label":"Education"}, ...] (2-4 cards)
 flow                              items: ["Step 1","Step 2","Step 3"]
 chat                              items: [["user","question"],["ai","answer"], ...]
 access_bridge                     optional "left","right","caption"
 bigtext                           items: ["line 1","line 2", ...]
 balance                           items: ["Left label","Right label"]
 future                            items: [{"icon":"health","label":"Doctor"}, ... up to 4]
 keywords                          items: ["word","word", ...]
Icons: book translate health farm chart lock robot bulb globe people phone warning check gear flask scale code computer eye clock"""