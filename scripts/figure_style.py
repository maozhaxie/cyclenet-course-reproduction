"""Typesetting shared by the four black-and-white report figures."""
import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager


def configure():
    candidates = ("SimSun", "Noto Serif CJK SC", "Noto Sans CJK SC", "Microsoft YaHei",
                  "SimHei", "Source Han Serif SC", "PingFang SC", "WenQuanYi Zen Hei")
    installed = {item.name for item in font_manager.fontManager.ttflist}
    font = next((name for name in candidates if name in installed), None)
    matplotlib.rcParams.update({
        "font.family": ["DejaVu Serif", font] if font else ["DejaVu Serif"],
        "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
        "axes.axisbelow": True, "axes.linewidth": .7, "axes.unicode_minus": False,
        "legend.frameon": False, "legend.fontsize": 9, "hatch.linewidth": .7,
    })
    return font is not None


def save(fig, dest):
    from matplotlib import pyplot as plt
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(pad=.45)
    fig.savefig(dest, dpi=300, bbox_inches="tight", pad_inches=.06, facecolor="white")
    plt.close(fig)
