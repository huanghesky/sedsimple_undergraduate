"""
解析 SedSimple 输出 KVL 文件
重建每个 cell 在沉积时刻的属性 (sed1~4 比例 + 沉积水深),
并回算最终保留下来的现今地层
可视化剖面 + 保存数据

输入:  SedSimple 输出的 .kvl 文件 (含多个 TIME 块)
输出:
  - reconstructed_data.npz : 包含完整 3D 数据
  - profile_*.png          : 剖面可视化图
"""
import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

# ================================================================
# 配置
# ================================================================
INPUT_KVL  = Path("D:/4.23/output/dispersion_long_out.kvl")
OUTPUT_DIR = Path("D:/4.23/output/analysis")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 取哪一行做剖面 (Y 方向, 0-based)
PROFILE_ROW = 20    # 中间一行


def clip_profile_to_cap(values, upper_cap):
    """把剖面裁到给定上限以下."""
    return np.minimum(values, upper_cap)


def build_upper_cap(final_top):
    """按最终顶面裁剪，显示现今保留地层而不是统一海平面截线。"""
    return np.asarray(final_top, dtype=float)


# ================================================================
# 1. 解析 KVL 文件
# ================================================================
def parse_kvl(filepath):
    """
    流式解析 SedSimple 输出 KVL 文件.
    返回:
      header : dict, 含 SED_DIAMETERS, CELLSIDE, NCOLS, NROWS 等
      steps  : list of dict, 每个 dict 含:
        'time'     : float (ka)
        'sealevel' : float (m)
        'top'      : 2D array (NROWS, NCOLS), 顶面高程 (m)
        'sed1'     : 2D array, 粗砂比例
        'sed2'     : 2D array, 细砂比例
        'sed3'     : 2D array, 粉砂比例
        'sed4'     : 2D array, 黏土比例
    """
    print(f"[Parse] Reading {filepath}")
    
    header = {}
    steps = []
    current = None         # 当前正在读的 time step
    current_block = None   # 当前正在读的数据块名 ('top'/'sed1'/...)
    block_lines = []       # 累积的数据行

    def finalize_block():
        """把累积的数据行变成 2D array, 存到 current.

        SedSimple occasionally wraps or misplaces numeric text in long KVL
        blocks. Once the grid shape is known, parse by numeric token count
        rather than assuming one physical text line equals one grid row. If a
        block contains extra leading tokens, keep the last complete grid; this
        recovers cases where a stray sediment row appears before a TOP block.
        """
        nonlocal current_block, block_lines
        if current_block and block_lines:
            if "nrows" in header and "ncols" in header:
                nrows = int(header["nrows"])
                ncols = int(header["ncols"])
                expected = nrows * ncols
                values = np.fromstring(" ".join(block_lines), sep=" ", dtype=float)
                if values.size < expected:
                    raise ValueError(
                        f"{filepath}: block {current_block!r} at time "
                        f"{current.get('time', '?')} has {values.size} values, "
                        f"expected {expected}"
                    )
                if values.size > expected:
                    extra = values.size - expected
                    if extra % ncols == 0:
                        print(
                            f"[Parse] Warning: block {current_block!r} at time "
                            f"{current.get('time', '?')} has {extra} extra leading "
                            "values; keeping last complete grid"
                        )
                    else:
                        print(
                            f"[Parse] Warning: block {current_block!r} at time "
                            f"{current.get('time', '?')} has {extra} extra values; "
                            "keeping last complete grid"
                        )
                    values = values[-expected:]
                arr = values.reshape(nrows, ncols)
            else:
                arr = np.array([line.split() for line in block_lines], dtype=float)
                if current_block == "top":
                    header["nrows"], header["ncols"] = arr.shape
            current[current_block] = arr
        current_block = None
        block_lines = []

    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue

            # 检查是否是 keyword 行 (含 '=')
            if "=" in line and not line[0].isdigit() and not line[0] == "-":
                # 先收尾上一个数据块
                finalize_block()
                
                key, _, val = line.partition("=")
                key = key.strip().upper()
                val = val.strip()

                # 头部 keywords (一次性, val 非空)
                if key == "TITLE":
                    header["title"] = val.strip('"')
                elif key == "SED_DIAMETERS":
                    header["sed_diameters"] = [float(x) for x in val.split()]
                elif key == "CELLSIDE":
                    header["cellside"] = float(val)
                elif key in ("XORIGIN", "YORIGIN", "ROTATION"):
                    header[key.lower()] = float(val)

                # 时间步开始
                elif key == "TIME":
                    if current is not None:
                        steps.append(current)
                    current = {"time": float(val)}
                elif key == "SEALEVEL":
                    current["sealevel"] = float(val)

                # 数据块开始 (val 为空)
                elif key in ("TOP", "SED1", "SED2", "SED3", "SED4", "TECTONICS"):
                    current_block = key.lower()

            else:
                # 数据行
                if current_block is not None:
                    block_lines.append(line)

    # 收尾最后一个块和 step
    finalize_block()
    if current is not None:
        steps.append(current)

    # 推断网格尺寸
    if steps and "top" in steps[0] and ("nrows" not in header or "ncols" not in header):
        header["nrows"], header["ncols"] = steps[0]["top"].shape

    print(f"[Parse] Done: {len(steps)} time steps, "
          f"grid {header.get('nrows','?')} x {header.get('ncols','?')}")
    return header, steps


# ================================================================
# 2. 重建沉积体 (每个 time step 沉积层的属性)
# ================================================================
def reconstruct_deposits(header, steps):
    """
    对每个 time step (除第 0 个), 计算该时段新增的沉积层属性.

    SedSimple 的 TOP 包含构造位移。若直接用 curr.TOP - prev.TOP,
    构造沉降会被误判成侵蚀。这里在去构造位移坐标中计算层厚和保存关系:
      restored_top = TOP - TECTONICS
      thickness = delta(restored_top)
    最后再把保存下来的层面加回最终 TECTONICS, 得到现今高程域几何。

    返回: dict
      'time'        : 1D array (n_layers,), 该层沉积结束的时间 (ka)
      'sealevel'    : 1D array (n_layers,), 该层沉积时的海平面 (m)
      'top_before'  : 3D array (n_layers, NROWS, NCOLS), 沉积前顶面
      'top_after'   : 3D array (n_layers, NROWS, NCOLS), 沉积后顶面
      'top_before_restored'/'top_after_restored': 去构造位移后的层面
      'thickness'   : 3D array, 该层厚度 (m), <=0 表示无沉积或被侵蚀
      'sed1~4'      : 3D array, 该层的沉积物比例
      'depth_of_dep': 3D array, 沉积时的水深 (m), 正值=水面以下
                      公式: sealevel - top_before
      'preserved_base'     : 3D array, 该层在现今保留部分的底面
      'preserved_top'      : 3D array, 该层在现今保留部分的顶面
      'preserved_thickness': 3D array, 该层在现今仍保留的厚度
    """
    n_layers = len(steps) - 1
    nrows = header["nrows"]
    ncols = header["ncols"]

    print(f"[Reconstruct] Building {n_layers} layers, grid {nrows}x{ncols}")

    out = {
        "time":         np.zeros(n_layers),
        "sealevel":     np.zeros(n_layers),
        "top_before":   np.zeros((n_layers, nrows, ncols)),
        "top_after":    np.zeros((n_layers, nrows, ncols)),
        "top_before_restored": np.zeros((n_layers, nrows, ncols)),
        "top_after_restored": np.zeros((n_layers, nrows, ncols)),
        "tectonics_before": np.zeros((n_layers, nrows, ncols)),
        "tectonics_after": np.zeros((n_layers, nrows, ncols)),
        "thickness":    np.zeros((n_layers, nrows, ncols)),
        "sed1":         np.zeros((n_layers, nrows, ncols)),
        "sed2":         np.zeros((n_layers, nrows, ncols)),
        "sed3":         np.zeros((n_layers, nrows, ncols)),
        "sed4":         np.zeros((n_layers, nrows, ncols)),
        "depth_of_dep": np.zeros((n_layers, nrows, ncols)),
        "preserved_base_restored": np.zeros((n_layers, nrows, ncols)),
        "preserved_top_restored": np.zeros((n_layers, nrows, ncols)),
        "preserved_base": np.zeros((n_layers, nrows, ncols)),
        "preserved_top": np.zeros((n_layers, nrows, ncols)),
        "preserved_thickness": np.zeros((n_layers, nrows, ncols)),
    }

    zero_tectonics = np.zeros((nrows, ncols), dtype=float)
    for k in range(n_layers):
        prev = steps[k]
        curr = steps[k + 1]
        prev_tect = prev.get("tectonics", zero_tectonics)
        curr_tect = curr.get("tectonics", zero_tectonics)
        prev_restored = prev["top"] - prev_tect
        curr_restored = curr["top"] - curr_tect
        out["time"][k]            = curr["time"]
        out["sealevel"][k]        = curr["sealevel"]
        out["top_before"][k]      = prev["top"]
        out["top_after"][k]       = curr["top"]
        out["top_before_restored"][k] = prev_restored
        out["top_after_restored"][k] = curr_restored
        out["tectonics_before"][k] = prev_tect
        out["tectonics_after"][k] = curr_tect
        out["thickness"][k]       = curr_restored - prev_restored
        # 该时段沉积物比例直接用 curr 的 sed (代表新沉积部分)
        out["sed1"][k]            = curr.get("sed1", np.zeros((nrows, ncols)))
        out["sed2"][k]            = curr.get("sed2", np.zeros((nrows, ncols)))
        out["sed3"][k]            = curr.get("sed3", np.zeros((nrows, ncols)))
        out["sed4"][k]            = curr.get("sed4", np.zeros((nrows, ncols)))
        # 沉积水深 = 海平面 - 沉积前顶面
        # 正值 = 水下沉积, 负值 = 陆上 (无意义, 通常这种地方没沉积)
        out["depth_of_dep"][k]    = curr["sealevel"] - prev["top"]

    # 统计
    deposited_mask = out["thickness"] > 0
    eroded_mask    = out["thickness"] < 0
    print(f"[Reconstruct] Cells with deposition: {deposited_mask.sum():,}")
    print(f"[Reconstruct] Cells with erosion   : {eroded_mask.sum():,}")
    print(f"[Reconstruct] Total deposit volume : "
          f"{(out['thickness'][deposited_mask] * header['cellside']**2).sum():.2e} m^3")

    final_tectonics = steps[-1].get("tectonics", zero_tectonics)
    final_restored_top = steps[-1]["top"] - final_tectonics

    # 反向回算最终保存的现今地层:
    # 在去构造位移坐标中从最终顶面往下回推, 再映射回现今高程域。
    remaining_top = final_restored_top.copy()
    for k in range(n_layers - 1, -1, -1):
        layer_base = out["top_before_restored"][k]
        depos_thickness = np.maximum(out["thickness"][k], 0.0)
        layer_top = layer_base + depos_thickness

        preserved_top = np.minimum(layer_top, remaining_top)
        preserved_thickness = np.clip(preserved_top - layer_base, 0.0, depos_thickness)
        preserved_base = preserved_top - preserved_thickness

        out["preserved_top_restored"][k] = preserved_top
        out["preserved_base_restored"][k] = preserved_base
        out["preserved_top"][k] = preserved_top + final_tectonics
        out["preserved_base"][k] = preserved_base + final_tectonics
        out["preserved_thickness"][k] = preserved_thickness

        # 更老的层只能保留到当前保留层的底面以下。
        remaining_top = np.minimum(remaining_top, preserved_base)

    preserved_mask = out["preserved_thickness"] > 0
    print(f"[Reconstruct] Cells preserved at present: {preserved_mask.sum():,}")
    print(f"[Reconstruct] Total preserved volume   : "
          f"{(out['preserved_thickness'][preserved_mask] * header['cellside']**2).sum():.2e} m^3")
    out["reconstruction_mode"] = np.array("tectonics_restored")

    return out


# ================================================================
# 3. 可视化剖面 (取一行 Y, 画 X-Z 剖面)
# ================================================================
def plot_profile(header, steps, deposits, row_idx, output_dir):
    """画几个剖面图: 只显示现今保留下来的地层"""
    ncols     = header["ncols"]
    cellside  = header["cellside"]
    x_axis    = np.arange(ncols) * cellside / 1000   # km

    # 提取该 row 所有时间步的 top
    n_steps = len(steps)
    tops    = np.array([s["top"][row_idx, :] for s in steps])    # (n_steps, ncols)
    times   = np.array([s["time"] for s in steps])
    sea_levels = np.array([s["sealevel"] for s in steps])
    final_surface = float(sea_levels[-1])
    initial_top = tops[0, :]
    final_top = tops[-1, :]
    upper_cap = build_upper_cap(final_top)

    # ----------------------------------------------------------------
    # 图 1: 时间-空间剖面 (每隔几个 step 画一条 top 线)
    # ----------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(14, 6))
    n_show = min(n_steps, 50)
    show_idx = np.linspace(0, n_steps - 1, n_show).astype(int)
    cmap = plt.cm.viridis
    for i, idx in enumerate(show_idx):
        color = cmap(i / max(n_show - 1, 1))
        ax.plot(
            x_axis,
            clip_profile_to_cap(tops[idx, :], upper_cap),
            color=color,
            linewidth=0.7,
            alpha=0.7,
        )
    # 标记最终地形
    ax.plot(
        x_axis,
        clip_profile_to_cap(tops[-1, :], upper_cap),
        "r-",
        linewidth=2.0,
        label=f"Final (t={times[-1]:.0f} ka)",
    )
    # 海平面
    ax.axhline(y=final_surface, color="cyan", linestyle="--", linewidth=1, alpha=0.7,
               label=f"SL final = {final_surface:.1f} m")
    ax.set_xlabel("X (km)")
    ax.set_ylabel("Elevation (m)")
    ax.set_title(
        f"Topography evolution — row {row_idx}, "
        f"showing {n_show} of {n_steps} time steps"
    )
    visible_floor = float(np.min(tops))
    ax.set_ylim(visible_floor - 20.0, float(np.max(upper_cap)) + 5.0)
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    f1 = output_dir / "profile_topography.png"
    plt.savefig(f1, dpi=120)
    plt.close()
    print(f"[Plot] Saved {f1}")

    # ----------------------------------------------------------------
    # 图 2: 4 个粒级的沉积层属性 (沿 X 方向, 每 layer 一条带)
    # 用 pcolormesh 画 X vs time, 颜色 = sed_i 比例
    # ----------------------------------------------------------------
    fig, axes = plt.subplots(4, 1, figsize=(14, 12), sharex=True)
    sed_names = ["SED1 (Coarse sand 1.0mm)",
                 "SED2 (Fine sand 0.1mm)",
                 "SED3 (Silt 0.01mm)",
                 "SED4 (Clay 0.001mm)"]
    sed_keys  = ["sed1", "sed2", "sed3", "sed4"]
    
    layer_times = deposits["time"]   # (n_layers,)
    
    for ax, name, key in zip(axes, sed_names, sed_keys):
        # 取该 row 的所有 layer × ncols 的数据
        data = deposits[key][:, row_idx, :]   # (n_layers, ncols)
        # 只显示最终仍然保留的层
        thick = deposits["preserved_thickness"][:, row_idx, :]
        data_masked = np.where(thick > 0, data, np.nan)
        
        im = ax.pcolormesh(x_axis, layer_times, data_masked,
                           cmap="hot_r", vmin=0, vmax=1, shading="auto")
        plt.colorbar(im, ax=ax, label="Fraction")
        ax.set_ylabel("Time (ka)")
        ax.set_title(name)
    
    axes[-1].set_xlabel("X (km)")
    plt.tight_layout()
    f2 = output_dir / "profile_sediment_fractions.png"
    plt.savefig(f2, dpi=120)
    plt.close()
    print(f"[Plot] Saved {f2}")

    # ----------------------------------------------------------------
    # 图 3: 沉积水深 (depth_of_deposition)
    # ----------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(14, 5))
    depth = deposits["depth_of_dep"][:, row_idx, :]
    thick = deposits["preserved_thickness"][:, row_idx, :]
    depth_masked = np.where(thick > 0, depth, np.nan)
    depth_vmax = float(np.nanpercentile(depth_masked, 95))
    depth_vmax = max(depth_vmax, 50.0)

    im = ax.pcolormesh(x_axis, layer_times, depth_masked,
                       cmap="Blues", vmin=0, vmax=depth_vmax, shading="auto")
    plt.colorbar(im, ax=ax, label="Water depth (m)")
    ax.set_xlabel("X (km)")
    ax.set_ylabel("Time (ka)")
    ax.set_title(f"Depth of deposition — row {row_idx}\n"
                 "(depth = sealevel - top_before, 仅显示有沉积的位置)")
    plt.tight_layout()
    f3 = output_dir / "profile_depth_of_deposition.png"
    plt.savefig(f3, dpi=120)
    plt.close()
    print(f"[Plot] Saved {f3}")

    # ----------------------------------------------------------------
    # 图 4: 真实地层剖面 (X-Z 空间, 把每层堆叠起来, 颜色 = 主导粒级)
    # 这是最像文献 Figure 5d 的视图
    # ----------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(14, 6))
    n_layers = len(layer_times)
    # 用 RGB 三角混合表示粒级 (sed1=红, sed2=绿, sed4=蓝, sed3=黄)
    for k in range(n_layers):
        z_bot = deposits["preserved_base"][k, row_idx, :]
        z_top = deposits["preserved_top"][k, row_idx, :]
        thick_row = deposits["preserved_thickness"][k, row_idx, :]
        s1 = deposits["sed1"][k, row_idx, :]
        s2 = deposits["sed2"][k, row_idx, :]
        s3 = deposits["sed3"][k, row_idx, :]
        s4 = deposits["sed4"][k, row_idx, :]
        # RGB 颜色: 粗砂红 + 细砂绿 + 黏土蓝, 粉砂当作灰色加进去
        R = s1 + 0.5 * s3
        G = s2 + 0.5 * s3
        B = s4
        # 归一化避免溢出
        max_c = np.maximum(R + G + B, 1e-6)
        R, G, B = R/max_c, G/max_c, B/max_c
        # 只在有沉积的位置画
        for i in range(len(z_bot)):
            if thick_row[i] > 0:
                cell_cap = upper_cap[i]
                z_bot_clip = min(z_bot[i], cell_cap)
                z_top_clip = min(z_top[i], cell_cap)
                if z_top_clip <= z_bot_clip:
                    continue
                ax.fill_between([x_axis[i] - cellside/2000, x_axis[i] + cellside/2000],
                                z_bot_clip, z_top_clip,
                                color=(R[i], G[i], B[i]),
                                edgecolor="none")
    # 仅保留最终海平面参考线
    ax.axhline(y=final_surface, color="cyan", linestyle="--",
               linewidth=1, label=f"Final SL = {final_surface:.1f} m")
    ax.set_xlabel("X (km)")
    ax.set_ylabel("Elevation (m)")
    ax.set_title(f"Present-day preserved stratigraphic cross section — row {row_idx}\n"
                 "Color: R=coarse sand, G=fine sand, B=clay, mixed for silt")
    visible_floor = float(np.min(np.minimum(deposits["preserved_base"][:, row_idx, :], deposits["preserved_top"][:, row_idx, :])))
    ax.set_ylim(visible_floor - 20.0, float(np.max(upper_cap)) + 5.0)
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    f4 = output_dir / "profile_stratigraphy.png"
    plt.savefig(f4, dpi=120)
    plt.close()
    print(f"[Plot] Saved {f4}")


# ================================================================
# 4. 保存数据
# ================================================================
def save_npz(header, deposits, output_path):
    """保存重建的沉积体到 .npz, 方便后续分析."""
    np.savez_compressed(
        output_path,
        # 元数据
        sed_diameters = np.array(header["sed_diameters"]),
        cellside      = header["cellside"],
        nrows         = header["nrows"],
        ncols         = header["ncols"],
        # 时间序列
        time          = deposits["time"],
        sealevel      = deposits["sealevel"],
        # 3D 数据 (n_layers, NROWS, NCOLS)
        top_before    = deposits["top_before"],
        top_after     = deposits["top_after"],
        top_before_restored = deposits["top_before_restored"],
        top_after_restored  = deposits["top_after_restored"],
        tectonics_before = deposits["tectonics_before"],
        tectonics_after  = deposits["tectonics_after"],
        thickness     = deposits["thickness"],
        sed1          = deposits["sed1"],
        sed2          = deposits["sed2"],
        sed3          = deposits["sed3"],
        sed4          = deposits["sed4"],
        depth_of_dep  = deposits["depth_of_dep"],
        preserved_base_restored = deposits["preserved_base_restored"],
        preserved_top_restored = deposits["preserved_top_restored"],
        preserved_base = deposits["preserved_base"],
        preserved_top = deposits["preserved_top"],
        preserved_thickness = deposits["preserved_thickness"],
        reconstruction_mode = deposits.get("reconstruction_mode", np.array("tectonics_restored")),
    )
    size_mb = output_path.stat().st_size / 1024**2
    print(f"[Save] Saved {output_path} ({size_mb:.1f} MB)")


# ================================================================
# 主流程
# ================================================================
def main():
    parser = argparse.ArgumentParser(description="Parse a SedSimple KVL file and reconstruct preserved stratigraphy.")
    parser.add_argument("--input", type=Path, default=INPUT_KVL, help="SedSimple output KVL path")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR, help="Directory for figures and reconstructed_data.npz")
    parser.add_argument("--profile-row", type=int, default=PROFILE_ROW, help="Row index used for profile plots")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # 1. 解析
    header, steps = parse_kvl(args.input)
    
    # 2. 重建
    deposits = reconstruct_deposits(header, steps)
    
    # 3. 可视化
    plot_profile(header, steps, deposits, args.profile_row, args.output_dir)
    
    # 4. 保存
    save_npz(header, deposits, args.output_dir / "reconstructed_data.npz")
    
    print("\n[Done] All outputs in:", args.output_dir)


if __name__ == "__main__":
    main()
