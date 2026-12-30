"""Figures 1 to 4 of the manuscript and Figures S1 and S2 of the supplement.

Reads only the analysis outputs in outputs/ and data/ (nothing is recomputed).
One style definition below is applied to every figure.
Usage: python code/04_make_figures.py [output folder]     (default: outputs/figures)
"""
import json
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.colors import ListedColormap, BoundaryNorm, LinearSegmentedColormap
from matplotlib.patches import Patch, Rectangle, FancyArrowPatch, FancyBboxPatch
from matplotlib.lines import Line2D
from matplotlib import patheffects as pe

ROOT = Path(__file__).resolve().parent.parent
OUTDIR = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "outputs" / "figures"
OUT = ROOT / "outputs"
DATA = ROOT / "data"
SHP = ROOT / "maps" / "naturalearth_50m" / "ne_50m_admin_0_countries.shp"
(OUTDIR / "pdf").mkdir(parents=True, exist_ok=True)
(OUTDIR / "png").mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------------------- style (defined once)
fm.fontManager.addfont(ROOT / "fonts" / "Inter-Regular.otf")
WIDTH = 7.0                      # inches, one width for every figure
FS = 8                           # one font size for all text
INK = "#222222"
BLUE, ORANGE, SKY, GREY = "#2F5D8C", "#D98E3F", "#9DBEDB", "#8C8C8C"   # main, accent, light, neutral
HAIR = 0.5
mpl.rcParams.update({
    "font.family": "Inter", "font.weight": "normal", "font.size": FS,
    "axes.titlesize": FS, "axes.titleweight": "normal", "axes.labelsize": FS, "axes.labelweight": "normal",
    "xtick.labelsize": FS, "ytick.labelsize": FS, "legend.fontsize": FS, "legend.title_fontsize": FS,
    "figure.titleweight": "normal",
    "axes.linewidth": HAIR, "xtick.major.width": HAIR, "ytick.major.width": HAIR,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.edgecolor": INK, "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
    "lines.linewidth": 1.0, "patch.linewidth": HAIR,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
})
SEQ5 = ["#EAF1F7", "#CFE0EE", "#7FA8CC", "#2F5D8C", "#12294B"]      # single-hue ramp, greyscale-safe
PHASE_CMAP = ListedColormap(SEQ5)
PHASE_NORM = BoundaryNorm([0.5, 1.5, 2.5, 3.5, 4.5, 5.5], 5)
SCORE_CMAP = LinearSegmentedColormap.from_list("score", SEQ5)
PCT_CMAP = LinearSegmentedColormap.from_list("pct", ["#ffffff"] + SEQ5[1:])
HALO = [pe.withStroke(linewidth=1.8, foreground="white")]


def panel(ax, letter, x=-0.02, y=1.02, fig=None, xy=None):
    """Small regular-weight panel letter in the top-left corner."""
    if xy is not None:
        fig.text(xy[0], xy[1], letter, fontsize=FS + 1, va="top", ha="left")
    else:
        ax.text(x, y, letter, transform=ax.transAxes, fontsize=FS + 1, va="bottom", ha="right")


def save(fig, name):
    fig.savefig(OUTDIR / "pdf" / f"{name}.pdf", bbox_inches="tight", pad_inches=0.04,
                metadata={"Creator": None, "Producer": None, "CreationDate": None})
    fig.savefig(OUTDIR / "png" / f"{name}.png", dpi=600, bbox_inches="tight", pad_inches=0.04, metadata={"Software": None})
    plt.close(fig)


def txtcol(v, cut):
    return "white" if v >= cut else INK


# ----------------------------------------------------------------------------- shared lookups
COUNTRIES = {
    "AFG": ("AFG", "Afghanistan"), "BHR": ("BHR", "Bahrain"), "DJI": ("DJI", "Djibouti"),
    "EGY": ("EGY", "Egypt"), "IRN": ("IRN", "Iran (Islamic Republic of)"), "IRQ": ("IRQ", "Iraq"),
    "JOR": ("JOR", "Jordan"), "KWT": ("KWT", "Kuwait"), "LBN": ("LBN", "Lebanon"),
    "LBY": ("LBY", "Libya"), "MAR": ("MAR", "Morocco"), "OMN": ("OMN", "Oman"),
    "PAK": ("PAK", "Pakistan"), "PSE": ("PSE", "Palestine"), "QAT": ("QAT", "Qatar"),
    "SAU": ("KSA", "Saudi Arabia"), "SOM": ("SOM", "Somalia"), "SDN": ("SDN", "Sudan"),
    "SYR": ("SYR", "Syrian Arab Republic"), "TUN": ("TUN", "Tunisia"),
    "ARE": ("UAE", "United Arab Emirates"), "YEM": ("YEM", "Yemen"),
}
ABBR = {k: v[0] for k, v in COUNTRIES.items()}
NAME = {k: v[1] for k, v in COUNTRIES.items()}
DOMAINS = ["Leadership and governance", "Strategy and investment", "Legislation, policy and compliance",
           "Workforce", "Standards and interoperability", "Infrastructure", "Services and applications"]
bal = pd.read_csv(OUT / "primary_balance.csv")
ORDER = bal.sort_values("rank_am")["iso3"].tolist()          # highest to lowest mean domain score

# ----------------------------------------------------------------------------- maps
PROJ = "+proj=lcc +lat_1=15 +lat_2=40 +lat_0=27 +lon_0=30 +datum=WGS84 +units=m +no_defs"
_W = None


def world():
    global _W
    if _W is None:
        import geopandas as gpd
        from shapely.geometry import box
        g = gpd.read_file(SHP)
        g["iso3"] = g["ISO_A3_EH"]
        g.loc[g["ADM0_A3"] == "SOL", "iso3"] = "SOM"        # Somaliland drawn as part of Somalia
        g = g[["iso3", "geometry"]].dissolve(by="iso3", as_index=False)
        g = g.clip(box(-45, -30, 105, 75))
        _W = g.to_crs(PROJ)
    return _W


def ll(lon, lat):
    import geopandas as gpd
    from shapely.geometry import Point
    p = gpd.GeoSeries([Point(lon, lat)], crs=4326).to_crs(PROJ).iloc[0]
    return p.x, p.y


def extent(lon0, lat0, lon1, lat1):
    pts = [ll(a, b) for a in np.linspace(lon0, lon1, 9) for b in np.linspace(lat0, lat1, 9)]
    xs, ys = zip(*pts)
    return min(xs), max(xs), min(ys), max(ys)


def anchor(iso):
    geom = world().loc[world()["iso3"] == iso, "geometry"].iloc[0]
    if geom.geom_type == "MultiPolygon":
        geom = max(geom.geoms, key=lambda p: p.area)
    return geom.representative_point()


STATUS_FILL = {"approved": BLUE, "submitted_pending": ORANGE, "platform_prepopulated": SKY, "no_record": "white"}
STATUS_LABEL = {"approved": "Government approved", "submitted_pending": "Pending approval",
                "platform_prepopulated": "Prepopulated by the platform", "no_record": "No record"}


def latest_status():
    rec = pd.read_csv(DATA / "gdhm_emro_records_with_role.csv", dtype={"year": str})
    cur = rec[(rec["year"] != "Version1") & (rec["status"] != "no_record")]
    cur = cur.sort_values("year").groupby("iso3").tail(1)
    st = dict(zip(cur["iso3"], cur["status"]))
    return {i: st.get(i, "no_record") for i in COUNTRIES}


def draw_map(ax, st, box_ll, labels, fs=FS, bg=True):
    g = world()
    x0, x1, y0, y1 = extent(*box_ll)
    if bg:
        g.plot(ax=ax, color="#f2f2f2", edgecolor="white", linewidth=0.3)
    em = g[g["iso3"].isin(COUNTRIES)]
    em.plot(ax=ax, color=[STATUS_FILL[st[i]] for i in em["iso3"]], edgecolor="#555555", linewidth=0.3)
    nr = em[em["iso3"].map(st) == "no_record"]
    nr.plot(ax=ax, facecolor="white", edgecolor="#555555", linewidth=0.3, hatch="//////")
    for iso, pos in labels.items():
        if pos is None:
            pt = anchor(iso); tx, ty = pt.x, pt.y
            ax.text(tx, ty, ABBR[iso], ha="center", va="center", fontsize=fs, path_effects=HALO, zorder=6)
        elif len(pos) == 2:
            tx, ty = ll(*pos)
            ax.text(tx, ty, ABBR[iso], ha="center", va="center", fontsize=fs, path_effects=HALO, zorder=6)
        else:
            tx, ty = ll(pos[0], pos[1]); px, py = ll(pos[2], pos[3])
            ax.annotate(ABBR[iso], xy=(px, py), xytext=(tx, ty), ha="center", va="center", fontsize=fs,
                        path_effects=HALO, zorder=6,
                        arrowprops=dict(arrowstyle="-", lw=HAIR, color=INK, shrinkA=1, shrinkB=0))
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel(""); ax.set_ylabel("")
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_linewidth(HAIR); sp.set_color(INK)



def fade_edges(ax, fx=None, fy=None):
    """No frame: the map edge is the outline of the region's countries."""
    ax.axis("off")


def fig1():
    st = latest_status()
    boxA, boxB, boxC = (-17.5, -2.5, 75.5, 41.5), (33.0, 29.2, 40.0, 36.8), (46.0, 21.8, 57.8, 30.8)
    asp = lambda bl: (lambda e: (e[1] - e[0]) / (e[3] - e[2]))(extent(*bl))
    gap, legH, top_pad = 0.06, 0.30, 0.02
    hA = WIDTH / asp(boxA)
    hBC = (WIDTH - gap) / (asp(boxB) + asp(boxC))
    H = legH + hA + gap + hBC + top_pad
    fig = plt.figure(figsize=(WIDTH, H))
    axA = fig.add_axes([0, (hBC + gap) / H, 1, hA / H])
    wB = asp(boxB) * hBC
    axB = fig.add_axes([0, 0, wB / WIDTH, hBC / H])
    axC = fig.add_axes([(wB + gap) / WIDTH, 0, 1 - (wB + gap) / WIDTH, hBC / H])
    main_labels = {i: None for i in COUNTRIES if i not in {"BHR", "QAT", "KWT", "LBN", "PSE", "JOR", "ARE", "TUN", "DJI", "OMN", "SYR"}}
    main_labels.update({"TUN": (9.6, 38.6, 9.5, 34.0), "DJI": (39.0, 9.0, 42.6, 11.7), "OMN": (56.2, 19.8)})
    draw_map(axA, st, boxA, main_labels, bg=False)
    axA.axis("off")
    for bl, l in [(boxB, "B"), (boxC, "C")]:
        tx, ty = ll(bl[0] + 0.25, bl[3] - 0.25)
        axA.text(tx, ty, l, fontsize=FS - 1, ha="left", va="top", zorder=9, path_effects=HALO)
    draw_map(axB, st, boxB,
             {"SYR": (38.2, 35.0), "JOR": (37.2, 30.9), "LBN": (33.9, 34.7, 35.85, 33.9),
              "PSE": (33.7, 30.4, 35.2, 31.9), "EGY": (33.6, 29.6), "IRQ": (39.6, 33.2)})
    draw_map(axC, st, boxC,
             {"KWT": (49.2, 30.2, 47.6, 29.4), "BHR": (49.9, 27.6, 50.55, 26.05), "QAT": (52.6, 26.9, 51.2, 25.3),
              "ARE": (54.3, 23.9), "OMN": (56.6, 22.6), "SAU": (48.5, 24.0), "IRN": (54.0, 29.4)})
    # inset outlines on the main map
    for bl in [boxB, boxC]:
        lon0, lat0, lon1, lat1 = bl
        ring = ([ll(x, lat0) for x in np.linspace(lon0, lon1, 12)] + [ll(lon1, y) for y in np.linspace(lat0, lat1, 12)] +
                [ll(x, lat1) for x in np.linspace(lon1, lon0, 12)] + [ll(lon0, y) for y in np.linspace(lat1, lat0, 12)])
        rx, ry = zip(*ring)
        axA.plot(rx, ry, color=INK, lw=0.8, ls="--", zorder=7)
    counts = pd.Series(st).value_counts()
    handles = [Patch(facecolor=STATUS_FILL[k], edgecolor="#555555", linewidth=HAIR,
                     hatch="//////" if k == "no_record" else None,
                     label=f"{STATUS_LABEL[k]} ({int(counts.get(k, 0))})")
               for k in ["approved", "submitted_pending", "platform_prepopulated", "no_record"]]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=4, frameon=False,
               handlelength=1.4, columnspacing=1.4)
    for ax, l in [(axA, "A"), (axB, "B"), (axC, "C")]:
        ax.text(0.012 if ax is axA else 0.03, 0.985 if ax is axA else 0.975, l, transform=ax.transAxes, fontsize=FS + 1, va="top", ha="left",
                path_effects=HALO, zorder=8)
    save(fig, "Figure_1")


# ----------------------------------------------------------------------------- Figure 2: rank stability and sensitivity
def fig2():
    rd = pd.read_csv(OUT / "primary_rank_distribution.csv").set_index("iso3").loc[ORDER]
    sob = pd.read_csv(OUT / "primary_sobol.csv")
    sob = sob[sob["output"] == "Mean absolute rank shift"].set_index("factor")
    factors = ["Aggregation function", "Item set", "Aggregation level", "Domain weights", "Missing-item rule"]
    nB = len(factors)
    rh = 0.26
    g = world()
    x0, x1, y0, y1 = extent(-17.5, -2.5, 75.5, 41.5)
    mapH = WIDTH * (y1 - y0) / (x1 - x0)
    padTop, legA, padMid, botB = 0.28, 0.62, 0.50, 0.45
    H = padTop + mapH + legA + padMid + nB * rh + botB
    fig = plt.figure(figsize=(WIDTH, H))
    axA = fig.add_axes([0, (botB + nB * rh + padMid + legA) / H, 1, mapH / H])
    L, W = 0.25, 0.53
    axB = fig.add_axes([L, botB / H, W, nB * rh / H])
    # A  map of the share of simulated scorings at the reference rank
    keep = {c: rd.loc[c, f"p_rank_{i + 1}"] * 100 for i, c in enumerate(ORDER)}
    cmap = LinearSegmentedColormap.from_list("st", ["#EAF1F7", "#7FA8CC", BLUE, SEQ5[-1]])
    nrm = mpl.colors.Normalize(vmin=85, vmax=100)
    em = g[g["iso3"].isin(COUNTRIES)]
    inc = em[em["iso3"].isin(ORDER)]
    em[~em["iso3"].isin(ORDER)].plot(ax=axA, color="#dcdcdc", edgecolor="#9a9a9a", linewidth=0.3)
    inc.plot(ax=axA, color=[cmap(nrm(keep[c])) for c in inc["iso3"]], edgecolor="#555555", linewidth=0.3)
    axA.set_xlim(x0, x1); axA.set_ylim(y0, y1); axA.set_aspect("equal"); axA.axis("off")
    fade_edges(axA, fx=0.10, fy=0.14)
    yl = (botB + nB * rh + padMid + legA * 0.40) / H
    cbx = fig.add_axes([0.10, yl, 0.30, 0.09 / H])
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=nrm, cmap=cmap), cax=cbx, orientation="horizontal", ticks=[85, 90, 95, 100])
    cb.outline.set_linewidth(HAIR); cbx.tick_params(width=HAIR, length=2, labelsize=FS - 1)
    cbx.set_title("Simulated scorings keeping the reference rank (%)", fontsize=FS - 1, pad=3)
    fig.legend(handles=[Patch(facecolor="#dcdcdc", edgecolor="none", label="No government-approved record")],
               loc="center left", bbox_to_anchor=(0.55, yl + 0.05 / H), frameon=False, fontsize=FS - 1)
    fig.text(0.008, 1 - 0.04 / H, "A", fontsize=FS + 1, va="top")
    fig.text(0.035, 1 - 0.04 / H, "Stability of each country's reference rank", fontsize=FS, va="top")
    # B  total-order index split into the part acting alone and the part through interactions
    sv = sob.loc[factors]
    for r, f in enumerate(factors):
        s1, st = sv.loc[f, "S1"], sv.loc[f, "ST"]
        axB.barh(r, s1, height=0.58, color=BLUE, edgecolor="none")
        axB.barh(r, st - s1, left=s1, height=0.58, color="#9DBEDB", edgecolor="none")
        axB.text(st + 0.012, r, f"{st:.2f}", ha="left", va="center", fontsize=FS - 1, color=INK)
    axB.set_yticks(range(nB)); axB.set_yticklabels(factors)
    axB.set_ylim(nB - 0.5, -0.5); axB.set_xlim(0, 0.8)
    axB.set_xticks([0, 0.2, 0.4, 0.6, 0.8]); axB.tick_params(length=0)
    axB.set_xlabel("Total-order sensitivity index, share of variance in the mean absolute rank shift")
    for x in [0.2, 0.4, 0.6, 0.8]:
        axB.axvline(x, color="#efefef", lw=0.6, zorder=0)
    for sp in axB.spines.values():
        sp.set_visible(False)
    yB = (nB * rh + botB + 0.14) / H
    fig.text(0.008, yB, "B", fontsize=FS + 1, va="bottom")
    fig.text(0.035, yB, "Sensitivity of ranks to each scoring choice", fontsize=FS, va="bottom")
    axB.legend(handles=[Patch(facecolor=BLUE, label="Acting alone (first order)"),
                        Patch(facecolor="#9DBEDB", label="Through interactions")],
               loc="lower right", bbox_to_anchor=(1.40, 1.02), ncol=2, frameon=False, fontsize=FS - 1,
               handlelength=1.2, columnspacing=1.0)
    save(fig, "Figure_2")


# ----------------------------------------------------------------------------- Figure 3: domain scores
def fig3():
    d = pd.read_csv(OUT / "domain_scores_analysed_records.csv", dtype={"year": str})
    d = d[d["analytic_role"] == "Primary analysis"].set_index("iso3")
    g = world()
    x0, x1, y0, y1 = extent(-17.5, -2.5, 75.5, 41.5)
    pw = (WIDTH - 0.12) / 2
    ph = pw * (y1 - y0) / (x1 - x0)
    tH, gapH, legH = 0.20, 0.10, 0.55
    H = 4 * (tH + ph) + 3 * gapH + 0.05
    fig = plt.figure(figsize=(WIDTH, H))
    norm = mpl.colors.Normalize(vmin=1, vmax=5)
    CM = LinearSegmentedColormap.from_list("ds", ["#CFE0EE", "#7FA8CC", BLUE, SEQ5[-1]])
    em = g[g["iso3"].isin(COUNTRIES)]
    prim = em[em["iso3"].isin(d.index)]
    other = em[~em["iso3"].isin(d.index)]
    letters = "ABCDEFG"
    for k, dom in enumerate(DOMAINS):
        r, c = k // 2, k % 2
        left = c * (pw + 0.12)
        bottom = H - (r + 1) * (tH + ph) - r * gapH
        ax = fig.add_axes([left / WIDTH, bottom / H, pw / WIDTH, ph / H])
        other.plot(ax=ax, color="#dcdcdc", edgecolor="#9a9a9a", linewidth=0.3)
        prim.plot(ax=ax, color=[CM(norm(d.loc[i, dom])) for i in prim["iso3"]], edgecolor="#555555", linewidth=0.3)
        ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_aspect("equal"); ax.axis("off")
        fade_edges(ax, fx=0.10, fy=0.14)
        fig.text(left / WIDTH, (bottom + ph + 0.03) / H, f"{letters[k]}   {dom}", fontsize=FS, va="bottom", ha="left")
    # legend in the free slot
    left = (pw + 0.12); bottom = H - 4 * (tH + ph) - 3 * gapH
    cax = fig.add_axes([(left + 0.35) / WIDTH, (bottom + ph * 0.58) / H, (pw - 0.7) / WIDTH, 0.10 / H])
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=CM), cax=cax, orientation="horizontal", ticks=[1, 2, 3, 4, 5])
    cb.outline.set_linewidth(HAIR); cax.tick_params(width=HAIR, length=2, labelsize=FS - 1)
    cax.set_title("Domain score (phase units, 1–5)", fontsize=FS - 1, pad=3)
    fig.legend(handles=[Patch(facecolor="#dcdcdc", edgecolor="none", label="No government-approved record")],
               loc="center", bbox_to_anchor=((left + pw / 2) / WIDTH, (bottom + ph * 0.25) / H), frameon=False, fontsize=FS - 1)
    save(fig, "Figure_3")


# ----------------------------------------------------------------------------- Figures 5 and S1
PT = {"MAR": (-6.0, 31.8), "EGY": (29.8, 26.5), "IRQ": (43.3, 33.0), "PAK": (69.5, 29.0), "SAU": (44.8, 23.6),
      "SOM": (45.5, 5.5), "AFG": (65.5, 33.6), "YEM": (47.6, 15.6), "ARE": (54.3, 23.9), "JOR": (36.4, 31.0)}


def pair_map(g, rest, inc, pend, pairs, iso, x0, x1, y0, y1, mapH, n, name):
    fig = plt.figure(figsize=(WIDTH, mapH + 0.1))
    ax = fig.add_axes([0.0, 0.05 / (mapH + 0.1), 1.0, mapH / (mapH + 0.1)])
    g.plot(ax=ax, color="#f3f3f3", edgecolor="white", linewidth=0.3)
    rest.plot(ax=ax, color="#e4e4e4", edgecolor="white", linewidth=0.3)
    inc.plot(ax=ax, color="#CFE0EE", edgecolor="#8a8a8a", linewidth=0.3)
    if len(pend):
        pend.plot(ax=ax, facecolor="none", edgecolor=ORANGE, linewidth=1.3)
    cmap = LinearSegmentedColormap.from_list("pp", ["#9DBEDB", SEQ5[-1]])
    nrm = mpl.colors.Normalize(vmin=50, vmax=90)
    used = {}
    for w, l, p in sorted(pairs, key=lambda t: t[2]):
        (ax_, ay), (bx, by) = ll(*PT[iso[w]]), ll(*PT[iso[l]])
        key = tuple(sorted((iso[w], iso[l])))
        rad = 0.28 if (bx - ax_) >= 0 else -0.28
        c = cmap(nrm(p))
        ax.add_patch(FancyArrowPatch((ax_, ay), (bx, by), connectionstyle=f"arc3,rad={rad}", arrowstyle="-|>,head_length=4,head_width=2.2",
                                     color=c, lw=0.6 + 2.2 * (p - 50) / 40, shrinkA=6, shrinkB=7, zorder=4))
        mx, my = (ax_ + bx) / 2, (ay + by) / 2
        dx, dy = bx - ax_, by - ay
        lx, ly = mx + rad * dy * 0.5 * -1 * -1, my - rad * dx * 0.5
        ax.text(lx, ly, f"{p:.0f}", ha="center", va="center", fontsize=FS - 2, color=INK, zorder=6,
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.9))
    for c in set(i for w, l, _ in pairs for i in (iso[w], iso[l])) | set(iso):
        px, py = ll(*PT[c])
        ax.scatter(px, py, s=10, color=INK, zorder=5)
        ax.text(px, py + 0.0, "  " + ABBR[c], fontsize=FS - 1, ha="left", va="bottom", zorder=6, color="#9A5B1A" if c in ("AFG", "JOR", "YEM") else INK)
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_aspect("equal"); ax.axis("off")
    cbx = ax.inset_axes([0.03, 0.40, 0.27, 0.025])
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=nrm, cmap=cmap), cax=cbx, orientation="horizontal", ticks=[50, 60, 70, 80, 90])
    cb.outline.set_linewidth(HAIR); cbx.tick_params(width=HAIR, length=2, labelsize=FS - 1)
    cb.set_label("Share of rankings placing the country at the\ntail of the arrow above the country at its head (%)", fontsize=FS - 1)
    hs = [Patch(facecolor="#CFE0EE", edgecolor="#8a8a8a", lw=0.3, label="Included"), Patch(facecolor="#e4e4e4", label="Not included")]
    if len(pend):
        hs.append(Patch(facecolor="none", edgecolor=ORANGE, lw=1.3, label="Record pending approval"))
    ax.legend(handles=hs, loc="lower left", bbox_to_anchor=(0.02, 0.04), frameon=False, fontsize=FS - 1)
    save(fig, name)



def slider_row(ax, r, left, right, p, lc, rc):
    """One pair: track from 50% (even) to 100% (certain), bar to the share, % beside the dot."""
    ax.plot([50, 100], [r, r], color="#ECECEC", lw=5, solid_capstyle="butt", zorder=1)
    ax.plot([50, p], [r, r], color=BLUE, lw=5, solid_capstyle="butt", zorder=2)
    ax.text(p + 1.2, r, f"{p:.0f}%", ha="left", va="center", fontsize=FS - 1.5, color=INK, zorder=3)
    ax.text(48.5, r, left, ha="right", va="center", fontsize=FS - 0.5, color=lc)
    ax.text(101.5, r, right, ha="left", va="center", fontsize=FS - 0.5, color=rc)


def slider_axes(ax, n):
    ax.set_ylim(n - 0.5, -0.5); ax.set_xlim(50, 100); ax.axis("off")


def chips(pairs, order, iso, names, mrp, n, name):
    tc = lambda k: "#9A5B1A" if iso[k] in ("AFG", "JOR", "YEM") else INK
    ps = sorted(pairs, key=lambda t: -t[2])
    H = 0.22 * len(ps) + 0.25
    fig, ax = plt.subplots(figsize=(WIDTH, H))
    fig.subplots_adjust(left=0.32, right=0.74, top=1 - 0.12 / H, bottom=0.08 / H)
    for r, (w, l, p) in enumerate(ps):
        slider_row(ax, r, NAME[iso[w]], NAME[iso[l]], p, tc(w), tc(l))
    slider_axes(ax, len(ps))
    save(fig, name)


def weight_free(prefix, name, split=None, map_only=False):
    po = json.loads((OUT / f"{prefix}_poset.json").read_text())
    ah = pd.read_csv(OUT / f"{prefix}_poset_average_height.csv")
    mrp = pd.read_csv(OUT / f"{prefix}_poset_mrp.csv", index_col=0)
    names = ah["country"].tolist(); iso = ah["iso3"].tolist(); n = len(iso)
    idx = {nm: i for i, nm in enumerate(names)}
    above = {i: set() for i in range(n)}
    for a, b in po["dominance"]:
        above[idx[b]].add(idx[a])
    # enumerate linear extensions and count positions
    P = np.zeros((n, n)); exts = 0

    def walk(placed, seq):
        nonlocal exts
        if len(seq) == n:
            exts += 1
            for pos, k in enumerate(seq):
                P[k, pos] += 1
            return
        for k in range(n):
            if k not in placed and above[k] <= placed:
                placed.add(k); seq.append(k); walk(placed, seq); seq.pop(); placed.discard(k)
    walk(set(), [])
    assert exts == po["n_linear_extensions"]
    P = P / exts * 100
    PENDING = {"AFG", "JOR", "YEM"}
    tcol = lambda k: "#9A5B1A" if iso[k] in PENDING else INK
    order = ah.sort_values("average_height").index.tolist()
    comp = {(idx[a], idx[b]) for a, b in po["dominance"]}
    pairs = []
    for x in range(n):
        for y in range(x + 1, n):
            if (x, y) not in comp and (y, x) not in comp:
                p = mrp.loc[names[x], names[y]] * 100
                pairs.append((x, y, p) if p >= 50 else (y, x, 100 - p))
    pairs.sort(key=lambda t: (t[2], -ah.loc[t[0], "average_height"]))

    big = n > 8
    npair = len(pairs)
    g = world()
    x0, x1, y0, y1 = extent(-17.5, -2.5, 75.5, 41.5)
    mapH = WIDTH * (y1 - y0) / (x1 - x0)
    pairH = 0.22 * npair
    legH = 0.62
    single = split or map_only
    topA = 0.05 if single else 0.25
    H = topA + mapH + legH + (0 if single else pairH + 0.52)
    fig = plt.figure(figsize=(WIDTH, H))
    axA = fig.add_axes([0.0, 1 - (topA + mapH) / H, 1.0, mapH / H])
    yl = 1 - (topA + mapH + legH * 0.62) / H
    cbx = fig.add_axes([0.10, yl, 0.30, 0.09 / H])

    # A  map of average position, with the range of positions
    em = g[g["iso3"].isin(COUNTRIES)]
    inc = em[em["iso3"].isin(iso)]
    rest = em[~em["iso3"].isin(iso)]
    cmap = LinearSegmentedColormap.from_list("ah", [SEQ5[-1], SEQ5[2], "#EAF1F7"])
    nrm = mpl.colors.Normalize(vmin=1, vmax=n)
    rest.plot(ax=axA, color="#dcdcdc", edgecolor="#9a9a9a", linewidth=0.3)
    avg = dict(zip(ah["iso3"], ah["average_height"]))
    lo = dict(zip(ah["iso3"], ah["min_position"])); hi = dict(zip(ah["iso3"], ah["max_position"]))
    inc.plot(ax=axA, color=[cmap(nrm(avg[c])) for c in inc["iso3"]], edgecolor="#555555", linewidth=0.3)
    pend = inc[inc["iso3"].isin(PENDING)]
    if len(pend):
        pend.plot(ax=axA, facecolor="none", edgecolor=ORANGE, linewidth=1.3)
    POS = {"MAR": (-8.6, 30.2), "EGY": (29.8, 26.5), "IRQ": (43.3, 32.6), "PAK": (69.5, 29.0), "SAU": (44.8, 23.6),
           "SOM": (46.0, 5.0), "AFG": (65.5, 33.6), "YEM": (47.6, 15.6)}
    CALL = {"ARE": ((60.5, 20.0), (54.3, 23.9)), "JOR": ((30.0, 36.5), (36.4, 31.0))}

    def lab(c):
        a, l, h = avg[c], int(lo[c]), int(hi[c])
        return f"{a:.1f}" if l == h else f"{a:.1f}\n{l}–{h}"
    for c in []:
        a = avg[c]
        if c in POS:
            tx, ty = ll(*POS[c])
            axA.text(tx, ty, lab(c), ha="center", va="center", fontsize=FS - 1, linespacing=1.0,
                     color="white" if a <= n * 0.45 else INK, zorder=6)
        else:
            (tl, tb), (pl, pb) = CALL[c]
            tx, ty = ll(tl, tb); px, py = ll(pl, pb)
            axA.annotate(lab(c), xy=(px, py), xytext=(tx, ty), ha="center", va="center", fontsize=FS - 1, zorder=6,
                         linespacing=1.0, arrowprops=dict(arrowstyle="-", lw=HAIR, color=INK, shrinkA=2, shrinkB=0))
    axA.set_xlim(x0, x1); axA.set_ylim(y0, y1); axA.set_aspect("equal")
    fade_edges(axA)
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=nrm, cmap=cmap), cax=cbx, orientation="horizontal", ticks=range(1, n + 1))
    cb.outline.set_linewidth(HAIR); cbx.tick_params(width=HAIR, length=2, labelsize=FS - 1)
    cbx.set_title("Average position across rankings (1 = top)", fontsize=FS - 1, pad=3)
    hs = [Patch(facecolor="#dcdcdc", edgecolor="none", label="No government-approved record" if not len(pend) else "Not included")]
    if len(pend):
        hs.append(Patch(facecolor="none", edgecolor=ORANGE, lw=1.3, label="Record pending approval"))
    fig.legend(handles=hs, loc="center left", bbox_to_anchor=(0.55, yl + 0.05 / H), frameon=False, fontsize=FS - 1,
               ncol=1)

    if single:
        save(fig, name)
        if not split:
            return
        chips(pairs, order, iso, names, mrp, n, split)
        return
    # B  pairs not ordered by dominance, slider style as in Figure S2
    axB = fig.add_axes([0.32, 0.14 / H, 0.42, pairH / H])
    ps = sorted(pairs, key=lambda t: -t[2])
    for r, (w, l, p) in enumerate(ps):
        slider_row(axB, r, NAME[iso[w]], NAME[iso[l]], p, INK, INK)
    slider_axes(axB, npair)
    fig.text(0.008, 1 - 0.05 / H, "A", fontsize=FS + 1, va="top")
    fig.text(0.008, (0.14 + pairH + 0.12) / H, "B", fontsize=FS + 1, va="bottom")
    fig.text(0.035, (0.14 + pairH + 0.12) / H, f"Pairs not ordered by dominance ({npair} of {n * (n - 1) // 2})", fontsize=FS, va="bottom")
    save(fig, name)


if __name__ == "__main__":
    fig1(); fig2(); fig3()
    weight_free("primary", "Figure_4", map_only=True); weight_free("sens_pending", "Figure_S1", split="Figure_S2")
    print("done")
