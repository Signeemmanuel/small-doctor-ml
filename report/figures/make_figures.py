"""Builds every figure in the report from the project's own data.

Run from anywhere:  python report/figures/make_figures.py
Sources: the 77-point deployment ranking embedded in mosquito/index.html (same numbers as
HUMBUG_PRESENTATION.md, section 4), the audio clips in mosquito/media/sounds, and the results
tables in NOTEBOOK_EXPERIMENTS.md (copied below where noted).
"""
import json, re, wave, pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import spectrogram

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent
SOUNDS = ROOT / "mosquito" / "media" / "sounds"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7,
    "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 5.8, "axes.linewidth": .5,
    "xtick.major.width": .5, "ytick.major.width": .5, "lines.linewidth": 1, "savefig.bbox": "tight",
    "savefig.pad_inches": .01, "axes.spines.top": False, "axes.spines.right": False,
})
FAM = {"mel": ("log-mel 2D CNN", "#7f7f8f"), "mfcc": ("MFCC", "#d9a400"), "mb": ("MobileNetV2", "#e0453a"),
       "bc": ("BC-ResNet", "#5664e6"), "ds": ("DS-CNN", "#18a874"), "tc": ("TC-ResNet8", "#9b5de5"),
       "dense": ("Small DenseNet", "#f08a4b")}


def read_wav(name):
    w = wave.open(str(SOUNDS / name)); sr = w.getframerate()
    x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float64); w.close()
    return x - x.mean(), sr


# ---------------------------------------------------------------- Fig. 1: the rig rumble
def fig_spectra():
    clips = [("lab-rumble.wav", "(a) train mosquito (cup)"),
             ("field-hum.wav", "(b) test mosquito (field)")]
    fig, axes = plt.subplots(1, 2, figsize=(3.3, 1.35), sharey=True)
    for ax, (name, title) in zip(axes, clips):
        x, sr = read_wav(name)
        f, t, S = spectrogram(x, fs=sr, window="hann", nperseg=512, noverlap=448)
        D = 10 * np.log10(S + 1e-12); D = np.clip(D, D.max() - 60, None)
        ax.pcolormesh(t, f, D, cmap="magma", shading="gouraud", rasterized=True)
        ax.axhline(150, color="#5ef2b0", lw=.8, ls="--")
        P = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2; hz = np.fft.rfftfreq(len(x), 1 / sr)
        low = 100 * P[hz < 100].sum() / P.sum()
        ax.text(.97, .93, (f"{low:.1f}%" if low >= .1 else "<0.1%") + " of energy < 100 Hz", transform=ax.transAxes, ha="right", va="top",
                color="white", fontsize=5.8)
        ax.set_ylim(0, 1500); ax.set_title(title, pad=2); ax.set_xlabel("time (s)")
    axes[0].set_ylabel("frequency (Hz)")
    axes[1].text(1.9, 170, "150 Hz", color="#5ef2b0", fontsize=5.5, ha="right", va="bottom")
    fig.savefig(HERE / "fig_spectra.pdf", dpi=300); plt.close(fig)


# ---------------------------------------------------------------- Fig. 3: Pareto frontier
def load_p77():
    html = (ROOT / "mosquito" / "index.html").read_text(encoding="utf-8")
    return json.loads(re.search(r"const P77 = (\[\[.*?\]\]);", html).group(1))


def fig_pareto():
    P = load_p77()  # [id, name, evaluation, uJ, recall %, projected, on frontier, family]
    fig, ax = plt.subplots(figsize=(6.75, 1.6))
    ax.axvspan(1, 4.2, color="#e0453a", alpha=.06, lw=0)
    ax.axvline(1, color="#18a874", ls="--", lw=.9); ax.axvline(4, color="#e0453a", ls=":", lw=.9)
    ax.text(.985, 52, "our 1 µJ budget", color="#18a874", rotation=90, ha="right", va="bottom", fontsize=6)
    ax.text(3.92, 52, "card 4 µJ", color="#e0453a", rotation=90, ha="right", va="bottom", fontsize=6)
    for fam, (lab, c) in FAM.items():
        pts = [q for q in P if q[7] == fam]
        for proj in (0, 1):
            sub = [q for q in pts if q[5] == proj]
            if sub:
                ax.scatter([q[3] for q in sub], [q[4] for q in sub], s=11, lw=.7, zorder=3,
                           facecolors="none" if proj else c, edgecolors=c, label=lab if proj == 0 else None)
    fr = sorted({(q[3], q[4]) for q in P if q[6]})
    xs = [fr[0][0]]; ys = [fr[0][1]]
    for e, r in fr[1:]:
        xs += [e, e]; ys += [ys[-1], r]
    ax.plot(xs, ys, color="#18a874", lw=1.2, zorder=2, label="Pareto frontier")
    names = {"P69": "Base CNN, 25% filters", "P64": "flux logistic (QAT)", "P59": "flux MLP 6-bit",
             "P39": "half-width Base CNN", "P18": "distilled compact DS-CNN", "P01": "pruned DenseNet + QAT"}
    off = {"P69": (4, -9), "P64": (-4, 3), "P59": (-4, 3), "P39": (-4, 3), "P18": (-5, 3), "P01": (5, 1)}
    for q in P:
        if q[0] in names:
            ha = "left" if off[q[0]][0] > 0 else "right"
            ax.annotate(names[q[0]], (q[3], q[4]), xytext=off[q[0]], textcoords="offset points", fontsize=5.6, ha=ha)
    b = next(q for q in P if q[0] == "P68")
    ax.scatter([b[3]], [b[4]], s=60, facecolors="none", edgecolors="black", lw=.9, zorder=4)
    ax.annotate("original baseline\n1.358 µJ, 24.3%", (b[3], b[4]), xytext=(8, -14), textcoords="offset points", fontsize=5.8)
    ax.set_xscale("log"); ax.set_xlim(.15, 4.2); ax.set_ylim(0, 85)
    ax.set_xticks([.2, .3, .5, 1, 2, 3, 4]); ax.set_xticklabels(["0.2", "0.3", "0.5", "1", "2", "3", "4"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("estimated energy per 1.92 s window (µJ, log scale, includes the audio front end)")
    ax.set_ylabel("pooled test recall @ 1% FA (%)")
    ax.legend(ncol=9, loc="lower center", bbox_to_anchor=(.5, 1.0), frameon=False, handletextpad=.2, columnspacing=.9, borderaxespad=.1)
    ax.text(.99, .03, "hollow = projected cost (packed or simulated low-bit)", transform=ax.transAxes, ha="right", fontsize=5.3)
    fig.savefig(HERE / "fig_pareto.pdf", dpi=300); plt.close(fig)


# ---------------------------------------------------------------- Fig. 4: what each lever buys
def fig_levers():
    fig, axes = plt.subplots(1, 3, figsize=(6.75, 1.55), gridspec_kw={"width_ratios": [1, 1.15, 1.15]})
    # (a) FP32 vs INT8 energy with the card's formula (FP32: 3.7 + 0.9 pJ per MAC, 4 bytes per number)
    ax = axes[0]
    names = ["Original\nbaseline", "DS-CNN\nwide", "MFCC\nMLP"]
    fp32, int8 = [11.29, 5.54, 5.12], [1.358, .696, .351]
    xi = np.arange(3); w = .36
    ax.bar(xi - w / 2, fp32, w, color="#9a9aaa", label="FP32 (est.)")
    ax.bar(xi + w / 2, int8, w, color="#18a874", label="INT8 PTQ")
    for i in range(3):
        ax.text(xi[i] - w / 2, fp32[i] + .2, f"{fp32[i]:.1f}", ha="center", fontsize=5.5)
        ax.text(xi[i] + w / 2, int8[i] + .2, f"{int8[i]:.2f}", ha="center", fontsize=5.5)
    ax.axhline(4, color="#e0453a", ls=":", lw=.8); ax.text(2.5, 4.15, "4 µJ", color="#e0453a", fontsize=5.5, ha="right")
    ax.set_xticks(xi); ax.set_xticklabels(names); ax.set_ylabel("µJ / window"); ax.set_ylim(0, 12.8)
    ax.legend(frameon=False, loc="upper right"); ax.set_title("(a) precision: FP32 vs INT8", pad=2)
    # (b) MobileNetV2 ladder (NOTEBOOK_EXPERIMENTS.md, section 6)
    ax = axes[1]
    pr = [("INT8", 2.63, 74.3), ("60%", 1.52, 71.3), ("40%", 1.15, 70.9), ("25%", .67, 62.0)]
    q4 = [("QAT4", 1.59, 74.2), ("60%+QAT4", .96, 74.0), ("40%+QAT4", .75, 73.0), ("25%+QAT4", .46, 64.8)]
    ax.axvline(1, color="#18a874", ls="--", lw=.7)
    ax.plot([p[1] for p in pr], [p[2] for p in pr], "o-", ms=3, color="#e0453a", label="channel pruning (INT8)")
    ax.plot([p[1] for p in q4], [p[2] for p in q4], "s--", ms=3, color="#5664e6", mfc="none", label="+ 4-bit weights (proj.)")
    ax.scatter([1.58], [67.8], marker="x", s=14, color="black", lw=.8, label="75% magnitude sparsity", zorder=3)
    for a, b in zip(pr, q4):
        ax.annotate("", (b[1], b[2]), (a[1], a[2]), arrowprops=dict(arrowstyle="->", lw=.5, color="#888"))
    for lab, e, r in pr: ax.annotate(lab, (e, r), xytext=(2, -7), textcoords="offset points", fontsize=5.2)
    ax.set_xlabel("µJ / window"); ax.set_ylabel("recall (%)"); ax.set_ylim(60, 77)
    ax.legend(frameon=False, loc="lower right", fontsize=5.2); ax.set_title("(b) MobileNetV2: prune, then pack", pad=2)
    # (c) MFCC flux MLP precision sweep (section 8)
    ax = axes[2]
    pts = [("INT8", .351, 34.6), ("8-bit QAT", .356, 34.0), ("6-bit QAT", .325, 33.3), ("4-bit QAT", .297, 10.5),
           ("8→4", .351, 33.7), ("4→8", .302, 11.5), ("HGQ2 light", .346, 34.3), ("HGQ2 strong", .342, 33.7)]
    ax.axvspan(0, .232, color="#5664e6", alpha=.12, lw=0)
    ax.text(.236, 21, "front-end\nfloor\n0.232 µJ", fontsize=5.3, color="#5664e6", va="center")
    for lab, e, r in pts:
        ax.scatter([e], [r], s=12, color="#e0453a" if r < 20 else "#d9a400", zorder=3)
    ax.annotate("INT8, 8-bit, 8→4, HGQ2\n(0.342–0.356 µJ)", (.35, 34.6), xytext=(.353, 22), fontsize=5.2, ha="center",
                arrowprops=dict(arrowstyle="-", lw=.4, color="#888"))
    ax.annotate("6-bit QAT", (.325, 33.3), xytext=(-3, 3), textcoords="offset points", fontsize=5.2, ha="right")
    ax.annotate("4 bits in layer 1:\nrecall collapses", (.299, 11), xytext=(.27, 3.5), fontsize=5.2, ha="center",
                arrowprops=dict(arrowstyle="-", lw=.4, color="#888"))
    ax.set_xlim(.22, .37); ax.set_ylim(0, 42); ax.set_xlabel("µJ / window"); ax.set_ylabel("recall (%)")
    ax.set_title("(c) MFCC MLP: fewer bits, little saved", pad=2)
    fig.tight_layout(w_pad=1.0)
    fig.savefig(HERE / "fig_levers.pdf", dpi=300); plt.close(fig)


if __name__ == "__main__":
    fig_spectra(); fig_pareto(); fig_levers()
    print("figures written to", HERE)
