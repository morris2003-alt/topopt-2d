"""
wing_rib.py — topology optimization of a 2D wing rib (aerospace example)
========================================================================
A wing rib is the plate inside a wing that keeps the airfoil shape and carries the
air loads from the skin into the spars. This script asks topopt.top where material
should go inside the rib.

Simplified 2D plane-stress model (not a certified rib design):
- Shape: NACA 2412 airfoil, chord along x. Upper/lower surfaces are taken as
  camber line +/- half thickness (thickness added vertically, a common simplification).
- Passive void: everything outside the airfoil.
- Passive solid: a skin flange along the whole outline and two spar webs at 25 % and
  70 % chord, each about 1.2 % of the chord thick.
- Supports: the rib is attached to the spars -> all nodes on the two spar lines are fixed.
- Load: lift, total magnitude 1, applied upward on the upper surface. Chordwise
  weighting w(xc) = sqrt((1 - xc) / (xc + 0.02)): high near the leading edge and
  falling to zero at the trailing edge, the usual shape of a lift distribution.
- Volume: 30 % of the free (non-passive) material inside the airfoil.
- Filter radius rmin = 1 % of nelx, so the minimum member size is the same on both meshes.

The solver (fem.py, topopt.py) is unchanged; this file only defines the problem.
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from scipy.ndimage import binary_erosion
import topopt
from style import INK2, ORANGE

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
os.makedirs(OUT, exist_ok=True)

M, P, T = 0.02, 0.4, 0.12          # NACA 2412
SPARS = (0.25, 0.70)               # spar positions, fraction of chord
DESIGN_VF = 0.30                   # volume fraction of the free material


def naca(xc):
    """Upper and lower surface heights (fraction of chord) of the NACA 4-digit airfoil."""
    xc = np.clip(xc, 0.0, 1.0)
    yt = 5 * T * (0.2969 * np.sqrt(xc) - 0.1260 * xc - 0.3516 * xc**2 + 0.2843 * xc**3 - 0.1036 * xc**4)
    yc = np.where(xc < P, M / P**2 * (2 * P * xc - xc**2),
                  M / (1 - P)**2 * ((1 - 2 * P) + 2 * P * xc - xc**2))
    return yc + yt, yc - yt


def geometry(nelx):
    """Grid size and airfoil placement for a given number of elements along x."""
    margin = 2
    chord = nelx - 2 * margin
    xs = np.linspace(0, 1, 2001)
    yu, yl = naca(xs)
    nely = int(np.ceil((yu.max() - yl.min()) * chord)) + 2 * margin
    y0 = margin - yl.min() * chord      # height of the chord line in the grid
    return dict(margin=margin, chord=chord, nely=nely, y0=y0)


def masks(nelx, nely, g):
    """Element masks: inside the airfoil, skin flange, spar webs.
    Skin and spar thickness are ~1.2 % of the chord, so they keep their size when the mesh is refined."""
    skin = spar_w = max(2, int(round(0.012 * g["chord"])))
    I, J = np.meshgrid(np.arange(nelx), np.arange(nely))
    xc = (I + 0.5 - g["margin"]) / g["chord"]
    yu, yl = naca(xc)
    ye = (J + 0.5 - g["y0"]) / g["chord"]
    inside = (xc >= 0) & (xc <= 1) & (ye <= yu) & (ye >= yl)
    skin_mask = inside & ~binary_erosion(inside, iterations=skin)
    spar_mask = np.zeros_like(inside)
    for s in SPARS:
        i0 = int(round(g["margin"] + s * g["chord"] - spar_w / 2))
        spar_mask[:, i0:i0 + spar_w] = True
    spar_mask &= inside
    return inside, skin_mask, spar_mask


def wing_rib(nelx, nely):
    g = geometry(nelx)
    assert nely == g["nely"], "use geometry(nelx)['nely'] for nely"
    inside, skin_mask, spar_mask = masks(nelx, nely, g)
    solid = (skin_mask | spar_mask).ravel()
    void = (~inside).ravel()

    ndof = 2 * (nelx + 1) * (nely + 1)
    nid = lambda i, j: j * (nelx + 1) + i

    # nodes that touch at least one inside element
    node_in = np.zeros((nely + 1, nelx + 1), bool)
    for dj in (0, 1):
        for di in (0, 1):
            node_in[dj:dj + nely, di:di + nelx] |= inside

    # supports: every node on the two spar lines
    fixed = []
    for s in SPARS:
        i = int(round(g["margin"] + s * g["chord"]))
        for j in np.nonzero(node_in[:, i])[0]:
            fixed += [2 * nid(i, j), 2 * nid(i, j) + 1]
    fixed = np.unique(fixed)

    # lift on the upper surface: top node of each column, weighted chordwise
    F = np.zeros(ndof)
    cols, w = [], []
    for i in range(nelx + 1):
        js = np.nonzero(node_in[:, i])[0]
        if js.size == 0:
            continue
        xc = (i - g["margin"]) / g["chord"]
        if xc <= 0 or xc >= 1:
            continue
        cols.append((i, js.max())); w.append(np.sqrt((1 - xc) / (xc + 0.02)))
    w = np.array(w) / np.sum(w)
    for (i, j), wi in zip(cols, w):
        F[2 * nid(i, j) + 1] = wi
    return dict(F=F, fixed=fixed, solid=solid, void=void)


def total_volfrac(nelx, nely, g):
    """top() constrains sum(x)/N over the whole grid; convert the design volume fraction."""
    inside, skin_mask, spar_mask = masks(nelx, nely, g)
    n_solid = (skin_mask | spar_mask).sum()
    n_free = inside.sum() - n_solid
    return (n_solid + DESIGN_VF * n_free) / inside.size, int(n_free), int(n_solid)


def run(nelx, rmin, record_every=0):
    g = geometry(nelx)
    nely = g["nely"]
    vf, n_free, n_solid = total_volfrac(nelx, nely, g)
    r = topopt.top(nelx, nely, vf, 3.0, rmin, ft="density", problem=wing_rib,
                   ctol=1e-4, max_iter=400, record_every=record_every)
    inside, skin_mask, spar_mask = masks(nelx, nely, g)
    free = inside & ~(skin_mask | spar_mask)
    r.update(g=g, inside=inside, design_vf=float(r["x"][free].mean()),
             gray=topopt.grayness(r["x"][free]), n_free=n_free, n_solid=n_solid)
    return r


def outline(ax, g, nelx):
    xs = np.linspace(0, 1, 400)
    yu, yl = naca(xs)
    X = g["margin"] + xs * g["chord"]
    ax.plot(X, g["y0"] + yu * g["chord"], color=ORANGE, lw=1.0)
    ax.plot(X, g["y0"] + yl * g["chord"], color=ORANGE, lw=1.0)
    for s in SPARS:
        ax.axvline(g["margin"] + s * g["chord"], color=INK2, lw=0.6, ls=":")


def show(ax, r, title):
    x = np.where(r["inside"], r["x"], np.nan)
    ax.imshow(x, cmap="gray_r", vmin=0, vmax=1, origin="lower", interpolation="none",
              extent=(0, r["nelx"], 0, r["nely"]))
    outline(ax, r["g"], r["nelx"])
    ax.set_title(title, fontsize=10)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def main():
    summary = {}
    runs = {}
    for nelx, rmin in ((300, 3.0), (450, 4.5)):
        print(f"wing rib {nelx} elements along the chord ...")
        r = run(nelx, rmin, record_every=4 if nelx == 300 else 0)
        runs[nelx] = r
        print(f"   c = {r['c']:.4f}  iterations {r['iters']} ({r['stop']})  "
              f"free-material volume {r['design_vf']:.3f}  grayness {r['gray']:.3f}")
        summary[f"rib_{nelx}"] = dict(nelx=nelx, nely=r["nely"], rmin=rmin, c=round(r["c"], 6),
                                      iters=r["iters"], stop=r["stop"],
                                      free_volume=round(r["design_vf"], 4),
                                      grayness=round(r["gray"], 4))

    fig, axs = plt.subplots(2, 1, figsize=(9, 3.6))
    for ax, nelx in zip(axs, runs):
        r = runs[nelx]
        show(ax, r, f"{nelx} × {r['nely']} elements,  rmin = {summary[f'rib_{nelx}']['rmin']}:  "
                    f"compliance {r['c']:.4f},  free material used {r['design_vf'] * 100:.1f}%")
    fig.suptitle("Wing rib, NACA 2412: lift on the upper skin, supported at the spars (dotted)",
                 x=0.02, ha="left", fontsize=11)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_wing_rib.png"), dpi=170); plt.close(fig)

    r = runs[300]
    fig, ax = plt.subplots(figsize=(8, 1.9))
    frames = r["snaps"]
    im = ax.imshow(np.where(r["inside"], frames[0], np.nan), cmap="gray_r", vmin=0, vmax=1,
                   origin="lower", interpolation="none", extent=(0, r["nelx"], 0, r["nely"]))
    outline(ax, r["g"], r["nelx"])
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    txt = ax.set_title("", fontsize=9)

    def update(k):
        im.set_data(np.where(r["inside"], frames[k], np.nan))
        # snapshots are taken at iteration 1 and then every 4th iteration
        txt.set_text(f"iteration {1 if k == 0 else 4 * k}" if k < len(frames) - 1
                     else f"final design, iteration {r['iters']}")
        return im, txt
    anim = FuncAnimation(fig, update, frames=len(frames))
    anim.save(os.path.join(OUT, "wing_rib_optimization.gif"), writer=PillowWriter(fps=12))
    plt.close(fig)

    with open(os.path.join(OUT, "wing_rib_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("Saved fig_wing_rib.png, wing_rib_optimization.gif and wing_rib_summary.json to results/")


if __name__ == "__main__":
    main()
