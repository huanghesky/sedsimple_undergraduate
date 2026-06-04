#!/usr/bin/env python3
"""Plot one noisy target tensor x_t as a Chinese 3D channel stack."""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--training-root",
        type=Path,
        default=Path("output/training_dataset_raw_java_sections_x6_16_masked_v2"),
    )
    parser.add_argument("--sample-id", type=int, default=437)
    parser.add_argument("--timestep", type=int, default=600)
    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20260513)
    parser.add_argument("--out-dir", type=Path, default=Path("output/noisy_target_tensor_stack_figures_zh"))
    parser.add_argument("--dpi", type=int, default=240)
    parser.add_argument("--max-stack-size", type=int, default=110)
    parser.add_argument("--stack-gap", type=float, default=0.36)
    return parser.parse_args()


def relabel_layers(layers):
    labels = [
        "含噪岩相 one-hot（15 通道）",
        "含噪沉积相 one-hot（8 通道）",
        "含噪孔隙度（1 通道）",
        "含噪 log10(k) 渗透率（1 通道）",
        "含噪 RGT（1 通道）",
    ]
    return [(label, image, cmap, vmin, vmax) for label, (_, image, cmap, vmin, vmax) in zip(labels, layers)]


def setup_chinese_fonts() -> None:
    chinese_font = Path("/home/huanghe/.fonts/NotoSansSC-Regular.otf")
    if chinese_font.is_file():
        font_manager.fontManager.addfont(str(chinese_font))
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(chinese_font)).get_name()
    candidates = ["Noto Sans CJK SC", "Noto Sans SC", "Microsoft YaHei", "SimHei", "DejaVu Sans"]
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in candidates:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name]
            break
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42


def main() -> int:
    args = parse_args()
    root = Path(__file__).resolve().parent
    noise_plot = load_module(root / "plot_noising_target_tensor_stack.py", "noise_plot")
    noise_plot.setup_fonts()
    setup_chinese_fonts()

    sample_dir = args.training_root / str(args.sample_id)
    section = noise_plot.load_npz(sample_dir / "section.npz")
    x0, valid_mask = noise_plot.build_target_tensor(section)

    alpha_bars = noise_plot.cosine_alpha_bars(args.timesteps)
    t = max(0, min(int(args.timestep), len(alpha_bars) - 1))
    rng = np.random.default_rng(args.seed + args.sample_id)
    eps = rng.standard_normal(x0.shape).astype(np.float32)
    xt = noise_plot.q_sample(x0, float(alpha_bars[t]), eps)

    layers = relabel_layers(noise_plot.decode_noisy_target(xt, valid_mask))
    title = r"含噪目标张量 $x_t$"
    subtitle = (
        f"cosine 加噪：t={t}，"
        + r"$\bar{\alpha}_t$"
        + f"={float(alpha_bars[t]):.3f}；26 个目标通道，不含 mask 通道"
    )
    out_base = args.out_dir / f"{args.sample_id:04d}_noisy_target_tensor_t{t:04d}_stack"
    noise_plot.plot_stack(out_base, layers, title, subtitle, args.max_stack_size, args.stack_gap, args.dpi)
    print(f"[done] noisy target tensor stack: {out_base.with_suffix('.png')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
