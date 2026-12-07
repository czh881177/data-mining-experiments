"""轻量绘图模块：仅用 numpy + Pillow 生成论文式图表。

（本环境没有 matplotlib，故自建极简绘图器，支持折线、柱状、中文标注、
对数轴、图例与网格。）
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ----------------------------------------------------------------------------
# 字体
# ----------------------------------------------------------------------------

_FONT_CANDIDATES = [
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\msyhbd.ttc",
    r"C:\Windows\Fonts\simhei.ttf",
    r"C:\Windows\Fonts\simsun.ttc",
]
_font_cache: dict[int, ImageFont.FreeTypeFont] = {}


def get_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    key = size * 10 + int(bold)
    if key in _font_cache:
        return _font_cache[key]
    bold_first = [r"C:\Windows\Fonts\msyhbd.ttc", r"C:\Windows\Fonts\simhei.ttf"]
    order = (bold_first + _FONT_CANDIDATES) if bold else _FONT_CANDIDATES
    for path in order:
        if os.path.exists(path):
            try:
                f = ImageFont.truetype(path, size)
                _font_cache[key] = f
                return f
            except Exception:
                continue
    f = ImageFont.load_default()
    _font_cache[key] = f
    return f


def text_size(draw: ImageDraw.ImageDraw, s: str, font) -> tuple[int, int]:
    box = draw.textbbox((0, 0), s, font=font)
    return box[2] - box[0], box[3] - box[1]


# ----------------------------------------------------------------------------
# 配色
# ----------------------------------------------------------------------------

PALETTE = [
    "#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd",
    "#8c564b", "#17becf", "#e377c2", "#7f7f7f", "#bcbd22",
]
GRID = "#dddddd"
AXIS = "#333333"


# ----------------------------------------------------------------------------
# 坐标轴
# ----------------------------------------------------------------------------


def _nice_ticks(lo: float, hi: float, n: int = 5) -> np.ndarray:
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return np.array([lo])
    raw = (hi - lo) / max(n, 1)
    mag = 10.0 ** np.floor(np.log10(raw))
    for m in (1, 2, 2.5, 5, 10):
        step = m * mag
        if raw <= step:
            break
    start = np.ceil(lo / step) * step
    ticks = np.arange(start, hi + step * 0.5, step)
    return ticks


@dataclass
class Series:
    x: np.ndarray
    y: np.ndarray
    label: str
    color: str
    marker: str | None = None
    yerr: np.ndarray | None = None
    style: str = "-"


class Axes:
    def __init__(self, figure: "Figure", box: tuple[int, int, int, int]):
        self.fig = figure
        self.box = box                       # (x0, y0, x1, y1) 像素
        self.series: list[Series] = []
        self.title = ""
        self.xlabel = ""
        self.ylabel = ""
        self.xlim: tuple[float, float] | None = None
        self.ylim: tuple[float, float] | None = None
        self.logy = False
        self.legend_loc = "best"
        self.show_legend = True
        self.xticks: np.ndarray | None = None
        self.xticklabels: list[str] | None = None
        self.bar_mode = False
        self.bar_width = 0.8

    # -- 数据 ---------------------------------------------------------------
    def plot(self, x, y, label="", color=None, marker=None, yerr=None, style="-"):
        color = color or PALETTE[len(self.series) % len(PALETTE)]
        self.series.append(Series(np.asarray(x, dtype=float),
                                  np.asarray(y, dtype=float),
                                  label, color, marker, yerr, style))
        return self

    def bar(self, x, y, label="", color=None, width=0.8):
        idx = len(self.series)
        color = color or PALETTE[idx % len(PALETTE)]
        self.series.append(Series(np.asarray(x, dtype=float),
                                  np.asarray(y, dtype=float),
                                  label, color, None, None, "bar"))
        self.bar_mode = True
        self.bar_width = width
        return self

    def axhline(self, y, color="#888888", style="--"):
        self.series.append(Series(np.array([np.nan]), np.array([y]), "",
                                  color, None, None, style))
        return self

    def set(self, title=None, xlabel=None, ylabel=None, xlim=None, ylim=None,
            logy=None, legend=None, xticks=None, xticklabels=None):
        if title is not None:
            self.title = title
        if xlabel is not None:
            self.xlabel = xlabel
        if ylabel is not None:
            self.ylabel = ylabel
        if xlim is not None:
            self.xlim = xlim
        if ylim is not None:
            self.ylim = ylim
        if logy is not None:
            self.logy = logy
        if legend is not None:
            self.show_legend = legend
        if xticks is not None:
            self.xticks = np.asarray(xticks, dtype=float)
        if xticklabels is not None:
            self.xticklabels = list(xticklabels)
        return self

    # -- 坐标变换 -----------------------------------------------------------
    def _ranges(self):
        xs, ys = [], []
        for s in self.series:
            if s.style == "bar" or s.style == "--":
                xs.append(s.x[np.isfinite(s.x)])
                ys.append(s.y[np.isfinite(s.y)])
            else:
                m = np.isfinite(s.x) & np.isfinite(s.y)
                xs.append(s.x[m])
                ys.append(s.y[m])
        xs = [a for a in xs if a.size]
        ys = [a for a in ys if a.size]
        xlo = min(float(a.min()) for a in xs) if xs else 0.0
        xhi = max(float(a.max()) for a in xs) if xs else 1.0
        ylo = min(float(a.min()) for a in ys) if ys else 0.0
        yhi = max(float(a.max()) for a in ys) if ys else 1.0
        if self.logy:
            pos = [a[a > 0] for a in ys if np.any(a > 0)]
            ylo = min(float(a.min()) for a in pos) if pos else 1e-3
            yhi = max(float(a.max()) for a in pos) if pos else 1.0
            ylo = 10 ** np.floor(np.log10(ylo))
            yhi = 10 ** np.ceil(np.log10(yhi))
            if yhi <= ylo:
                yhi = ylo * 10
        else:
            pad = 0.06 * (yhi - ylo + 1e-12)
            ylo, yhi = ylo - pad, yhi + pad
            if ylo > 0 and ylo < 0.12 * yhi:
                ylo = 0.0
        if self.xlim:
            xlo, xhi = self.xlim
        if self.ylim:
            ylo, yhi = self.ylim
        return xlo, xhi, ylo, yhi

    # -- 绘制 ---------------------------------------------------------------
    def draw(self, draw: ImageDraw.ImageDraw):
        x0, y0, x1, y1 = self.box
        xlo, xhi, ylo, yhi = self._ranges()

        def tx(v):
            return x0 + (v - xlo) / (xhi - xlo + 1e-12) * (x1 - x0)

        if self.logy:
            def ty(v):
                v = max(v, ylo)
                l0, l1 = np.log10(ylo), np.log10(yhi)
                return y1 - (np.log10(max(v, 1e-300)) - l0) / (l1 - l0 + 1e-12) * (y1 - y0)
        else:
            def ty(v):
                return y1 - (v - ylo) / (yhi - ylo + 1e-12) * (y1 - y0)

        # 网格
        if self.xticks is not None:
            xt = self.xticks
        else:
            xt = _nice_ticks(xlo, xhi, 6)
        if self.logy:
            l0, l1 = int(np.floor(np.log10(ylo))), int(np.ceil(np.log10(yhi)))
            yt = 10.0 ** np.arange(l0, l1 + 1)
        else:
            yt = _nice_ticks(ylo, yhi, 5)

        f_tick = get_font(self.fig.tick_size)
        for k, v in enumerate(xt):
            if v < xlo - 1e-9 or v > xhi + 1e-9:
                continue
            px = tx(v)
            draw.line([(px, y0), (px, y1)], fill=GRID, width=1)
            if self.xticklabels is not None and k < len(self.xticklabels):
                lab = self.xticklabels[k]
            else:
                lab = self._fmt(v)
            w, h = text_size(draw, lab, f_tick)
            draw.text((px - w / 2, y1 + 6), lab, font=f_tick, fill=AXIS)
        for v in yt:
            if v < ylo * (1 - 1e-9) or v > yhi * (1 + 1e-9):
                continue
            py = ty(v)
            draw.line([(x0, py), (x1, py)], fill=GRID, width=1)
            lab = self._fmt(v)
            w, h = text_size(draw, lab, f_tick)
            draw.text((x0 - 8 - w, py - h / 2 - 1), lab, font=f_tick, fill=AXIS)

        # 轴线
        draw.line([(x0, y0), (x0, y1)], fill=AXIS, width=2)
        draw.line([(x0, y1), (x1, y1)], fill=AXIS, width=2)

        # 数据
        for s in self.series:
            if s.style == "bar":
                bw = (x1 - x0) / max(len(s.x), 1) * self.bar_width
                for xi, yi in zip(s.x, s.y):
                    if not np.isfinite(yi):
                        continue
                    px = tx(xi)
                    py = ty(yi)
                    draw.rectangle([px - bw / 2, py, px + bw / 2, y1],
                                   fill=s.color, outline="#444444")
            elif s.style == "--":
                py = ty(float(s.y[0]))
                self._dashed(draw, (x0, py), (x1, py), s.color)
            else:
                m = np.isfinite(s.x) & np.isfinite(s.y)
                xs, ys = s.x[m], s.y[m]
                pts = [(tx(a), ty(b)) for a, b in zip(xs, ys)]
                if s.yerr is not None:
                    ye = np.asarray(s.yerr)[m]
                    for (px, py), e in zip(pts, ye):
                        if not np.isfinite(e):
                            continue
                        draw.line([(px, ty(e[1] if hasattr(e, "__len__") else py + e)),
                                   (px, ty(e[0] if hasattr(e, "__len__") else py - e))],
                                  fill=s.color, width=2)
                if len(pts) > 1 and s.style != "o":
                    draw.line(pts, fill=s.color, width=3, joint="curve")
                if s.marker or s.style == "o" or len(pts) == 1:
                    r = 4
                    for px, py in pts:
                        draw.ellipse([px - r, py - r, px + r, py + r],
                                     fill=s.color, outline="#ffffff")

        # 标题与轴标签
        f_lab = get_font(self.fig.label_size)
        f_tit = get_font(self.fig.title_size, bold=True)
        if self.title:
            w, h = text_size(draw, self.title, f_tit)
            draw.text(((x0 + x1) / 2 - w / 2, y0 - h - 10), self.title,
                      font=f_tit, fill="#111111")
        if self.xlabel:
            w, h = text_size(draw, self.xlabel, f_lab)
            draw.text(((x0 + x1) / 2 - w / 2, y1 + 30), self.xlabel,
                      font=f_lab, fill=AXIS)
        if self.ylabel:
            w, h = text_size(draw, self.ylabel, f_lab)
            im = Image.new("RGBA", (w + 4, h + 6), (0, 0, 0, 0))
            ImageDraw.Draw(im).text((0, 0), self.ylabel, font=f_lab, fill=AXIS)
            im = im.rotate(90, expand=True)
            self.fig.img.paste(im, (x0 - 52, int((y0 + y1) / 2 - im.height / 2)), im)

        if self.show_legend:
            self._legend(draw, x0, y0, x1)

    def _dashed(self, draw, p0, p1, color, dash=8, gap=6):
        (x0, y0), (x1, y1) = p0, p1
        length = np.hypot(x1 - x0, y1 - y0)
        if length < 1:
            return
        n = int(length // (dash + gap)) + 1
        ux, uy = (x1 - x0) / length, (y1 - y0) / length
        for i in range(n):
            s = i * (dash + gap)
            e = min(s + dash, length)
            draw.line([(x0 + ux * s, y0 + uy * s), (x0 + ux * e, y0 + uy * e)],
                      fill=color, width=2)

    def _legend(self, draw, x0, y0, x1):
        items = [(s.label, s.color, s.style) for s in self.series if s.label]
        if not items:
            return
        f = get_font(self.fig.tick_size)
        pad = 8
        wmax = max(text_size(draw, t, f)[0] for t, _, _ in items)
        lh = self.fig.tick_size + 10
        bw = wmax + 46
        bh = lh * len(items) + pad
        bx = x1 - bw - 6
        by = y0 + 6
        draw.rectangle([bx, by, bx + bw, by + bh], fill="#ffffff",
                       outline="#bbbbbb")
        for i, (t, c, st) in enumerate(items):
            yy = by + pad / 2 + i * lh + lh / 2
            if st == "bar":
                draw.rectangle([bx + 8, yy - 6, bx + 28, yy + 6], fill=c)
            else:
                draw.line([(bx + 8, yy), (bx + 30, yy)], fill=c, width=3)
                draw.ellipse([bx + 15, yy - 4, bx + 23, yy + 4], fill=c)
            draw.text((bx + 36, yy - lh / 2 + 2), t, font=f, fill="#222222")

    @staticmethod
    def _fmt(v: float) -> str:
        if v == 0:
            return "0"
        a = abs(v)
        if a >= 1000 or a < 0.01:
            return f"{v:.0e}".replace("e-0", "e-").replace("e+0", "e")
        if a >= 100:
            return f"{v:.0f}"
        if a >= 10:
            return f"{v:.1f}".rstrip("0").rstrip(".")
        if a >= 1:
            return f"{v:.2f}".rstrip("0").rstrip(".")
        return f"{v:.3f}".rstrip("0").rstrip(".")


# ----------------------------------------------------------------------------
# 画布
# ----------------------------------------------------------------------------


@dataclass
class Figure:
    width: int = 1200
    height: int = 800
    dpi_scale: int = 1
    tick_size: int = 18
    label_size: int = 20
    title_size: int = 21
    margin: tuple[int, int, int, int] = (95, 70, 55, 80)   # left, right, top, bottom
    img: Image.Image = field(init=False)
    draw: ImageDraw.ImageDraw = field(init=False)
    axes_list: list[Axes] = field(default_factory=list)

    def __post_init__(self):
        self.img = Image.new("RGB", (self.width, self.height), "#ffffff")
        self.draw = ImageDraw.Draw(self.img)

    def add_axes(self, rect: tuple[float, float, float, float]) -> Axes:
        """rect = (l, t, r, b)，取值 0~1 的相对位置。"""
        l, t, r, b = rect
        ml, mr, mt, mb = self.margin
        cw = self.width - ml - mr
        ch = self.height - mt - mb
        box = (int(ml + l * cw), int(mt + t * ch),
               int(ml + r * cw), int(mt + b * ch))
        ax = Axes(self, box)
        self.axes_list.append(ax)
        return ax

    def save(self, path: str) -> str:
        for ax in self.axes_list:
            ax.draw(self.draw)
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.img.save(path, dpi=(150, 150))
        return path


def short_name(label: str) -> str:
    """把方法名的中文/长名压缩为图例友好的短名。"""
    mapping = {
        "零填充": "Zero",
        "均值填充": "Mean",
        "线性插值": "Linear",
        "时间 k-NN 填充": "kNN",
        "迭代 SVD 补全": "IterSVD",
        "延迟嵌入岭回归": "Ridge-Delay",
        "FPRM (原文方法)": "FPRM",
        "DFC-FPRM (本文改进)": "DFC-FPRM",
    }
    return mapping.get(label, label)
