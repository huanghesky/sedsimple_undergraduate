#!/usr/bin/env python3
"""Plot how hat_target_tensor and target_tensor are compared for loss.

The figure is a paper-style schematic: predicted target tensor on the left,
true target tensor in the middle, and the masked multi-task loss components on
the right.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from PIL import Image, ImageChops


CHINESE_FONT = Path("/home/huanghe/.fonts/NotoSansSC-Regular.otf")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--hat-image",
        type=Path,
        default=Path("output/hat_target_tensor_stack_figures/0706_hat_target_tensor_stack.png"),
    )
    parser.add_argument(
        "--target-image",
        type=Path,
        default=Path("output/target_condition_tensor_stack_figures/0706_target_tensor_stack.png"),
    )
    parser.add_argument("--out-dir", type=Path, default=Path("output/tensor_loss_calculation_figures"))
    parser.add_argument("--name", default="0706_tensor_loss_calculation")
    parser.add_argument("--dpi", type=int, default=240)
    parser.add_argument("--keep-sample-title", action="store_true")
    parser.add_argument(
        "--drop-top-fraction",
        type=float,
        default=0.30,
        help="Crop this fraction from tensor-stack images to remove their internal title text.",
    )
    return parser.parse_args()


def setup_fonts() -> None:
    if CHINESE_FONT.is_file():
        font_manager.fontManager.addfont(str(CHINESE_FONT))
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(CHINESE_FONT)).get_name()
    candidates = [
        "Noto Sans CJK SC",
        "Noto Sans SC",
        "Microsoft YaHei",
        "SimHei",
        "Arial",
        "Helvetica",
        "DejaVu Sans",
        "Liberation Sans",
    ]
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in candidates:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name]
            break
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42


def trim_white(image: Image.Image, pad: int = 18, drop_top_fraction: float = 0.0) -> Image.Image:
    image = image.convert("RGB")
    bg = Image.new("RGB", image.size, (255, 255, 255))
    diff = ImageChops.difference(image, bg)
    bbox = diff.getbbox()
    if bbox is None:
        cropped = image
    else:
        left, top, right, bottom = bbox
        left = max(0, left - pad)
        top = max(0, top - pad)
        right = min(image.width, right + pad)
        bottom = min(image.height, bottom + pad)
        cropped = image.crop((left, top, right, bottom))
    if drop_top_fraction > 0.0:
        top = int(cropped.height * drop_top_fraction)
        cropped = cropped.crop((0, top, cropped.width, cropped.height))
    return cropped


def load_panel(path: Path, keep_sample_title: bool, drop_top_fraction: float) -> Image.Image:
    if not path.is_file():
        raise FileNotFoundError(path)
    return trim_white(Image.open(path), drop_top_fraction=0.0 if keep_sample_title else drop_top_fraction)


def add_box(
    ax,
    xy: tuple[float, float],
    wh: tuple[float, float],
    title: str,
    body: str,
    face: str,
    edge: str,
) -> None:
    x, y = xy
    w, h = wh
    rect = plt.Rectangle((x, y), w, h, transform=ax.transAxes, facecolor=face, edgecolor=edge, linewidth=1.4)
    ax.add_patch(rect)
    ax.text(x + 0.035, y + h - 0.055, title, transform=ax.transAxes, ha="left", va="top", fontsize=12, weight="bold", color="#1f2d3d")
    ax.text(x + 0.035, y + h - 0.16, body, transform=ax.transAxes, ha="left", va="top", fontsize=10.3, color="#26384d", linespacing=1.32)


def plot(args: argparse.Namespace) -> Path:
    setup_fonts()
    hat = load_panel(args.hat_image, args.keep_sample_title, args.drop_top_fraction)
    target = load_panel(args.target_image, args.keep_sample_title, args.drop_top_fraction)

    fig = plt.figure(figsize=(17.0, 8.6), dpi=args.dpi, facecolor="white")
    ax_hat = fig.add_axes([0.035, 0.22, 0.335, 0.62])
    ax_target = fig.add_axes([0.405, 0.22, 0.335, 0.62])
    ax_loss = fig.add_axes([0.775, 0.13, 0.20, 0.77])

    for ax, img, title in [
        (ax_hat, hat, r"预测目标张量 $\hat{x}_0$"),
        (ax_target, target, r"真实目标张量 $x_0$"),
    ]:
        ax.imshow(img)
        ax.set_title(title, fontsize=15, pad=10, weight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(1.2)
            spine.set_color("#334155")

    ax_loss.set_axis_off()
    ax_loss.text(0.50, 0.985, "mask 内多任务损失", transform=ax_loss.transAxes, ha="center", va="top", fontsize=15, weight="bold", color="#132238")

    add_box(
        ax_loss,
        (0.04, 0.74),
        (0.92, 0.18),
        "类别通道",
        "岩相：CE(15 类)\n沉积相：CE(8 类)\n逐像素比较类别概率与标签",
        "#eef6ff",
        "#4b83c3",
    )
    add_box(
        ax_loss,
        (0.04, 0.49),
        (0.92, 0.18),
        "连续属性通道",
        "孔隙度：L1\nlog10(k)：L1\n比较归一化后的连续数值",
        "#fff7ed",
        "#d97706",
    )
    add_box(
        ax_loss,
        (0.04, 0.27),
        (0.92, 0.15),
        "地层约束通道",
        "RGT：L1\n约束层位连续性与沉积顺序",
        "#f0fdf4",
        "#16a34a",
    )
    add_box(
        ax_loss,
        (0.04, 0.055),
        (0.92, 0.145),
        "总损失",
        r"$L=\lambda_c(L_{facies}+L_{dep})$" "\n" r"$+\lambda_p(L_{\phi}+L_{k})+\lambda_r L_{RGT}$",
        "#f8fafc",
        "#475569",
    )

    for x0, x1 in [(0.382, 0.412), (0.762, 0.785)]:
        ax_arrow = fig.add_axes([x0, 0.49, x1 - x0, 0.03])
        ax_arrow.set_axis_off()
        ax_arrow.annotate("", xy=(1.0, 0.5), xytext=(0.0, 0.5), xycoords="axes fraction", arrowprops=dict(arrowstyle="->", lw=2.2, color="#334155"))

    fig.text(0.565, 0.085, r"只在有效地质体区域 $\Omega$ 内计算；井点/空白区外不参与监督", ha="center", va="center", fontsize=12, color="#475569")
    fig.text(0.390, 0.94, "预测张量与目标张量按相同通道顺序对齐后逐像素计算损失", ha="center", va="center", fontsize=14, color="#1f2937")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / f"{args.name}.png"
    for suffix in ["png", "pdf", "svg"]:
        fig.savefig(out_path.with_suffix(f".{suffix}"), dpi=args.dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


def main() -> int:
    args = parse_args()
    out_path = plot(args)
    print(f"[done] wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
