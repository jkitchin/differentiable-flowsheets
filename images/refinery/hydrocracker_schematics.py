"""Generates the hydrocracker schematics in this folder (series flow, two-stage shared / separate loop).

Run from the repository root: python images/refinery/hydrocracker_schematics.py images/refinery
"""
import pathlib
import sys

OIL, GAS, H2 = "#1f4e79", "#2e7d32", "#b5651d"
INK, MUTED, FILL, BED, HATCH = "#222222", "#5f6b76", "#f4f6f8", "#d9dee4", "#c3cad2"
FONT = "font-family='Helvetica, Arial, sans-serif'"


class SVG:
    def __init__(self, w, h, title):
        self.w, self.h, self.title, self.items = w, h, title, []

    def add(self, s):
        self.items.append(s)

    def text(self, x, y, s, size=12, anchor="middle", color=INK, weight="normal"):
        self.add(f"<text x='{x}' y='{y}' {FONT} font-size='{size}' text-anchor='{anchor}' fill='{color}' "
                 f"font-weight='{weight}'>{s}</text>")

    def note(self, x, y, s, anchor="middle"):
        self.text(x, y, s, 10.5, anchor, MUTED)

    def line(self, pts, color=OIL, arrow=True):
        d = " ".join(f"{'M' if i == 0 else 'L'}{x},{y}" for i, (x, y) in enumerate(pts))
        da = "" if color == OIL else " stroke-dasharray='6 4'"
        mk = f" marker-end='url(#a{color[1:]})'" if arrow else ""
        self.add(f"<path d='{d}' fill='none' stroke='{color}' stroke-width='2'{da}{mk}/>")

    def node(self, x, y, color=OIL):
        self.add(f"<circle cx='{x}' cy='{y}' r='3.4' fill='{color}'/>")

    def reactor(self, cx, y, h, nbeds, label, sub, w=46):
        x, r = cx - w / 2, w / 2
        self.add(f"<rect x='{x}' y='{y}' width='{w}' height='{h}' rx='{r}' fill='{FILL}' stroke='{INK}' stroke-width='1.6'/>")
        top, bot, gap = y + r * 0.75, y + h - r * 0.75, 7
        bh = (bot - top - gap * (nbeds - 1)) / nbeds
        tops = []
        for k in range(nbeds):
            by = top + k * (bh + gap)
            tops.append(by)
            self.add(f"<rect x='{x + 5}' y='{by:.1f}' width='{w - 10}' height='{bh:.1f}' fill='{BED}'/>")
            self.add(f"<path d='M{x + 5},{by + bh:.1f} L{x + w - 5},{by:.1f}' stroke='{HATCH}' stroke-width='1'/>")
        return tops

    def label(self, x, y, name, sub):
        self.text(x, y, name, 12.5, weight="bold")
        self.note(x, y + 14, sub)

    def drum(self, x, y, name, sub, w=88, h=30):
        self.add(f"<rect x='{x}' y='{y}' width='{w}' height='{h}' rx='{h / 2}' fill='{FILL}' stroke='{INK}' stroke-width='1.6'/>")
        self.text(x + w / 2, y + h / 2 + 4, name, 12, weight="bold")
        if sub:
            self.note(x + w / 2, y + h + 14, sub)

    def box(self, x, y, w, h, name, sub="", dashed=False):
        da = " stroke-dasharray='4 3'" if dashed else ""
        self.add(f"<rect x='{x}' y='{y}' width='{w}' height='{h}' rx='5' fill='{FILL}' stroke='{INK}' stroke-width='1.4'{da}/>")
        lines = [name] + ([sub] if isinstance(sub, str) and sub else list(sub) if sub else [])
        y0 = y + h / 2 - 7 * (len(lines) - 1) + 4
        for k, t in enumerate(lines):
            if k == 0:
                self.text(x + w / 2, y0, t, 12)
            else:
                self.note(x + w / 2, y0 + 14 * k, t)

    def compressor(self, cx, cy, name):
        self.add(f"<circle cx='{cx}' cy='{cy}' r='16' fill='{FILL}' stroke='{INK}' stroke-width='1.4'/>")
        self.add(f"<path d='M{cx + 11},{cy - 10} L{cx - 11},{cy - 4} L{cx - 11},{cy + 4} L{cx + 11},{cy + 10} Z' "
                 f"fill='none' stroke='{INK}' stroke-width='1.2'/>")
        self.text(cx, cy + 31, name, 11)

    def cooler(self, cx, cy):
        self.add(f"<circle cx='{cx}' cy='{cy}' r='10' fill='white' stroke='{INK}' stroke-width='1.3'/>")
        self.add(f"<path d='M{cx - 7},{cy + 3} l3.5,-6 l3.5,6 l3.5,-6 l3.5,6' fill='none' stroke='{INK}' stroke-width='1'/>")

    def column(self, cx, y, h, products):
        w = 42
        x = cx - w / 2
        self.add(f"<rect x='{x}' y='{y}' width='{w}' height='{h}' rx='{w / 2}' fill='{FILL}' stroke='{INK}' stroke-width='1.6'/>")
        for k in range(1, 10):
            ty = y + 16 + k * (h - 32) / 10
            self.add(f"<line x1='{x + 4}' y1='{ty:.1f}' x2='{x + w - 4}' y2='{ty:.1f}' stroke='{HATCH}'/>")
        self.text(cx, y - 10, "fractionator", 12.5, weight="bold")
        n = len(products)
        for k, (name, col) in enumerate(products):
            py = y + 22 + k * (h - 100) / (n - 1)
            self.line([(x + w, py), (x + w + 40, py)], color=col)
            self.text(x + w + 47, py + 4, name, 12, anchor="start")

    def legend(self, x, y):
        for k, (c, s) in enumerate(((OIL, "oil"), (GAS, "recycle / treat gas"), (H2, "makeup H2, purge, acid gas"))):
            xx = x + k * 170
            self.line([(xx, y), (xx + 32, y)], color=c, arrow=False)
            self.text(xx + 40, y + 4, s, 11, anchor="start", color=MUTED)

    def render(self):
        defs = "".join(
            f"<marker id='a{c[1:]}' viewBox='0 0 10 10' refX='8' refY='5' markerWidth='6.5' markerHeight='6.5' "
            f"orient='auto'><path d='M0,0 L10,5 L0,10 z' fill='{c}'/></marker>" for c in (OIL, GAS, H2))
        return (f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {self.w} {self.h}' width='{self.w}' "
                f"height='{self.h}' role='img' aria-label='{self.title}'>\n<title>{self.title}</title>\n"
                f"<defs>{defs}</defs>\n<rect width='100%' height='100%' fill='white'/>\n"
                + "\n".join(self.items) + "\n</svg>\n")


PRODUCTS = [("off-gas (H2, C1, C2)", GAS), ("LPG", OIL), ("light naphtha", OIL), ("heavy naphtha", OIL),
            ("kerosene", OIL), ("diesel", OIL)]
HDR = 82          # treat-gas header
FEED_Y = 108      # reactor-top feed line
TOP = 124         # reactor tops


def gas_loop(s, vap_x, vap_y, y, to_x, tag="", makeup="makeup H2"):
    """HPS vapour at (vap_x, vap_y) up to y, into the amine; amine overhead back left at y - 60 through the
    purge to the compressor, whose outlet runs left to ``to_x``. Returns the compressor's x."""
    ax = vap_x + 40
    s.line([(vap_x, vap_y), (vap_x, y), (ax, y)], color=GAS)
    s.box(ax, y - 18, 84, 36, "amine" + tag)
    s.line([(ax + 42, y + 18), (ax + 42, y + 40)], color=H2)
    s.note(ax + 42, y + 53, "acid gas (H2S)")
    yt = y - 60
    cx = vap_x - 40
    s.line([(ax + 42, y - 18), (ax + 42, yt), (cx + 16, yt)], color=GAS)
    px = ax - 2
    s.node(px, yt, GAS)
    s.line([(px, yt), (px, yt - 30)], color=H2)
    s.note(px, yt - 36, "purge")
    s.compressor(cx, yt, "")
    s.note(cx - 4, yt - 24, "compressor" + tag)
    s.line([(cx, yt + 52), (cx, yt + 16)], color=H2)
    s.note(cx + 26, yt + 64, makeup, anchor="end")
    s.line([(cx - 16, yt), (to_x, yt)], color=GAS, arrow=False)
    return cx, yt


def front(s):
    """Fresh VGO -> R1 pretreat -> R2 cracking, with the treat gas and quench; returns geometry."""
    r1, r2 = 160, 300
    b1 = s.reactor(r1, TOP, 170, 2, "", "")
    b2 = s.reactor(r2, TOP, 250, 5, "", "")
    s.text(20, FEED_Y - 8, "fresh VGO", 12, anchor="start")
    s.line([(20, FEED_Y), (r1, FEED_Y), (r1, TOP)])
    s.line([(r1, TOP + 170), (r1, TOP + 186), (240, TOP + 186), (240, FEED_Y), (r2, FEED_Y), (r2, TOP)])
    s.label(r1, TOP + 206, "R1 pretreat", "HDN, HDS, saturation")
    # treat gas to the R1 inlet and the R1 quench
    s.line([(110, HDR), (110, FEED_Y - 2)], color=GAS)
    s.node(110, FEED_Y, OIL)
    s.line([(205, HDR), (205, b1[1] - 4), (r1 + 23, b1[1] - 4)], color=GAS)
    s.node(205, HDR, GAS)
    s.note(205, b1[1] + 14, "quench")
    # quench header for R2 (beds 2..5)
    qx = 360
    s.line([(qx, HDR), (qx, b2[-1] - 4)], color=GAS, arrow=False)
    s.node(qx, HDR, GAS)
    for t in b2[1:]:
        s.line([(qx, t - 4), (r2 + 23, t - 4)], color=GAS)
        s.node(qx, t - 4, GAS)
    s.note(qx + 6, b2[-1] + 24, "quench (solved)", anchor="middle")
    return dict(r1=r1, r2=r2, r2_bottom=TOP + 250, qx=qx)


def stage1_hps(s, g, x_join, fx, tag=""):
    r2, yb = g["r2"], g["r2_bottom"]
    ey = yb + 30
    s.line([(r2, yb), (r2, ey), (x_join, ey)])
    s.cooler(x_join + 12, ey)
    s.line([(x_join + 22, ey), (x_join + 48, ey)])
    s.drum(x_join + 48, ey - 15, "HPS" + tag, "")
    hx = x_join + 92
    s.line([(hx, ey + 15), (hx, ey + 52), (fx - 70, ey + 52), (fx - 70, 400), (fx - 21, 400)])
    s.note(hx + 60, ey + 46, "HPS liquid")
    s.label(r2 + 56, ey + 22, "R2 cracking", g["sub"])
    return ey, x_join + 48


def bottoms(s, fx, by, x_end):
    s.column(fx, 110, 330, PRODUCTS)
    s.line([(fx, 440), (fx, by), (x_end, by)])
    s.text(x_end + 6, by + 4, "UCO bleed", 12, anchor="start")
    s.node(x_end - 50, by)
    return x_end - 50


def header(s, x_to):
    s.line([(420, 190), (420, HDR), (110, HDR)], color=GAS, arrow=False)
    if x_to > 420:
        s.line([(420, HDR), (x_to, HDR)], color=GAS, arrow=False)
        s.node(420, HDR, GAS)


def series():
    s = SVG(1000, 560, "Series-flow hydrocracker (Hydrocracker)")
    s.text(20, 28, "Series flow: Hydrocracker", 16, anchor="start", weight="bold")
    s.note(20, 48, "The pretreat effluent, with its NH3 and H2S, goes straight to the cracker. Unconverted oil (UCO) "
                   "returns to the cracker inlet.", anchor="start")
    g = front(s)
    g["sub"] = "UCO recycle joins here"
    fx = 760
    ey, hps_x = stage1_hps(s, g, 440, fx)
    gas_loop(s, hps_x + 70, ey - 15, 260, 420)
    header(s, 420)
    s.note(260, HDR - 8, "treat gas (h2_oil)")
    xr = bottoms(s, fx, 478, 880)
    s.line([(xr, 478), (xr, 512), (270, 512), (270, FEED_Y + 2)])
    s.node(270, FEED_Y)
    s.note(545, 506, "UCO recycle (uco_recycle x bottoms)")
    s.legend(20, 545)
    return s


def r3_quench(s, r3, tops, qx, y_from, y_inlet):
    s.line([(qx, min(y_from, y_inlet)), (qx, tops[-1] - 4)], color=GAS, arrow=False)
    for t in tops[1:]:
        s.line([(qx, t - 4), (r3 + 23 if qx > r3 else r3 - 23, t - 4)], color=GAS)
        s.node(qx, t - 4, GAS)
    s.line([(qx, y_inlet), (r3 + 2 if qx > r3 else r3 - 2, y_inlet)], color=GAS)
    s.node(qx, y_inlet, GAS)
    s.node(r3, y_inlet, OIL)


def two_stage_shared():
    s = SVG(1120, 560, "Two-stage hydrocracker, shared gas loop (TwoStageHydrocracker)")
    s.text(20, 28, 'Two-stage, shared gas loop: TwoStageHydrocracker(gas_loop="shared")', 16, anchor="start", weight="bold")
    s.note(20, 48, "Stage 1 (R1 + R2) cracks the fresh feed in its own NH3 and H2S. The UCO goes to its own reactor R3, "
                   "which gets only scrubbed recycle gas.", anchor="start")
    g = front(s)
    g["sub"] = "stage 1"
    r3 = 490
    b3 = s.reactor(r3, TOP + 40, 190, 3, "", "")
    fx = 880
    ey, hps_x = stage1_hps(s, g, 560, fx)
    s.line([(r3, TOP + 230), (r3, ey - 2)])
    s.node(r3, ey)
    s.label(r3 + 68, TOP + 214, "R3 cracking", "stage 2: UCO only")
    gas_loop(s, hps_x + 70, ey - 15, 260, 420)
    header(s, 545)
    s.note(260, HDR - 8, "treat gas (h2_oil)")
    r3_quench(s, r3, b3, 545, HDR, FEED_Y + 34)
    s.note(600, FEED_Y + 30, "stage2_gas", anchor="start")
    s.note(600, FEED_Y + 44, "+ quench (solved)", anchor="start")
    xr = bottoms(s, fx, 478, 1000)
    s.line([(xr, 478), (xr, 512), (460, 512), (460, FEED_Y), (r3, FEED_Y), (r3, TOP + 40)])
    s.note(700, 506, "UCO to stage 2 (uco_recycle x bottoms)")
    s.legend(20, 545)
    return s


def two_stage_separate():
    s = SVG(1120, 810, "Two-stage hydrocracker, separate gas loops (TwoStageHydrocracker)")
    s.text(20, 28, 'Two-stage, separate gas loops: TwoStageHydrocracker(gas_loop="separate")', 16, anchor="start", weight="bold")
    s.note(20, 48, "Stage 2 (R3) has its own separator and recycle-gas loop, with its own makeup (stage2_h2_oil) "
                   "and optionally its own pressure (P_stage2).", anchor="start")
    g = front(s)
    g["sub"] = "stage 1"
    fx = 880
    ey, hps_x = stage1_hps(s, g, 440, fx, " 1")
    gas_loop(s, hps_x + 70, ey - 15, 260, 420, " 1")
    header(s, 420)
    s.note(260, HDR - 8, "treat gas, loop 1 (h2_oil)")
    # stage 2 row
    s.add(f"<line x1='20' y1='470' x2='840' y2='470' stroke='{HATCH}' stroke-dasharray='2 4'/>")
    s.text(20, 462, "stage 1", 11, anchor="start", color=MUTED, weight="bold")
    s.text(20, 488, "stage 2", 11, anchor="start", color=MUTED, weight="bold")
    xr = bottoms(s, fx, 478, 1000)
    r3, top3 = 200, 540
    uy = 512
    s.line([(xr, 478), (xr, uy), (r3, uy), (r3, top3)])
    s.note(620, uy - 6, "UCO to stage 2 (uco_recycle x bottoms)")
    b3 = s.reactor(r3, top3, 170, 3, "", "")
    s.label(r3 - 90, top3 + 90, "R3 cracking", "stage 2: UCO only")
    yb3 = top3 + 170
    e2 = yb3 + 26
    s.line([(r3, yb3), (r3, e2), (300, e2)])
    s.cooler(312, e2)
    s.line([(322, e2), (348, e2)])
    s.drum(348, e2 - 15, "HPS 2", "")
    s.line([(392, e2 + 15), (392, e2 + 34), (fx - 50, e2 + 34), (fx - 50, 420), (fx - 21, 420)])
    s.note(600, e2 + 28, "HPS 2 liquid")
    cx, yt = gas_loop(s, 420, e2 - 15, 640, 250, " 2", "makeup H2 (loop 2)")
    r3_quench(s, r3, b3, 250, yt, top3 - 14)
    s.note(256, yt + 72, "")
    s.legend(20, 798)
    return s


def main(out):
    p = pathlib.Path(out)
    p.mkdir(parents=True, exist_ok=True)
    (p / "hydrocracker-series.svg").write_text(series().render())
    (p / "hydrocracker-two-stage-shared.svg").write_text(two_stage_shared().render())
    (p / "hydrocracker-two-stage-separate.svg").write_text(two_stage_separate().render())


if __name__ == "__main__":
    main(sys.argv[1])
