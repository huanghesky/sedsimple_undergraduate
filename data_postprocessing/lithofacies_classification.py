"""
SedSimple 岩相分类与可视化
接续 parse_and_reconstruct.py 的输出 (reconstructed_data.npz)

流程:
  1. 加载 .npz 数据
  2. 按文献 Table 3 (Otoo & Hodgetts 2021) 的 14 条规则分类岩相
  3. 可视化:
     - 沉积物四分量剖面 (类似文献 Figure 7a)
     - 沉积深度剖面
     - 岩相分类剖面 (类似文献 Figure 7b)
     - 岩相体积占比柱状图

岩相编码 (文献 Table 3):
  0  Marine shale              海相页岩
  1  Muddy shallow bay fill    泥质浅湾充填
  2  Sandy shallow bay fill    砂质浅湾充填
  3  Channel fill sandstone    河道充填砂岩
  4  Lower shoreface units     下滨面
  5  Middle shoreface units    中滨面
  6  Upper shoreface units     上滨面
  7  Distal mouth bar units    远端河口坝
  8  Proximal mouth bar units  近端河口坝
  9  Tide-influenced sandstones 潮汐影响砂岩
  10 Fluvial channel sandstones 河流河道砂岩
  11 Coal                      煤层
  12 Coastal plain fines       海岸平原细粒
  13 Marine mudstone           海相泥岩
  14 Unclassified              未分类 (保底)

注意: 文献原表中规则用 "Or" 连接, 意味着任一条件满足即归为该类.
     这导致大量 cell 同时满足多个规则. 本脚本采用 "优先级匹配":
     按物理意义从浅水/近源到深水/远端排序, 第一个匹配的胜出.
"""
import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Rectangle

# ================================================================
# 配置
# ================================================================
INPUT_NPZ  = Path("D:/4.23/output/analysis/reconstructed_data.npz")
OUTPUT_DIR = Path("D:/4.23/output/analysis")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PROFILE_ROW = 20   # 与 05 脚本保持一致


def clip_profile_to_cap(values, upper_cap):
    """把剖面裁到给定上限以下."""
    return np.minimum(values, upper_cap)


def build_upper_cap(final_top):
    """按最终顶面裁剪，显示现今保留地层而不是统一海平面截线。"""
    return np.asarray(final_top, dtype=float)


# ================================================================
# 岩相定义
# ================================================================
LITHOFACIES_NAMES = [
    "Marine shale",              # 0
    "Muddy shallow bay fill",    # 1
    "Sandy shallow bay fill",    # 2
    "Channel fill sandstone",    # 3
    "Lower shoreface",           # 4
    "Middle shoreface",          # 5
    "Upper shoreface",           # 6
    "Distal mouth bar",          # 7
    "Proximal mouth bar",        # 8
    "Tide-influenced sandstone", # 9
    "Fluvial channel sandstone", # 10
    "Coal",                      # 11
    "Coastal plain fines",       # 12
    "Marine mudstone",           # 13
    "Unclassified",              # 14
]

# 14 种岩相 + 未分类的颜色 (参考文献 Figure 7b 配色)
LITHOFACIES_COLORS = [
    "#8B0000",   # 0  Marine shale - 深红
    "#CD5C5C",   # 1  Muddy bay fill - 浅红
    "#FFA07A",   # 2  Sandy bay fill - 肉色
    "#FFD700",   # 3  Channel fill sandstone - 金
    "#FF69B4",   # 4  Lower shoreface - 粉
    "#FF1493",   # 5  Middle shoreface - 深粉
    "#FFFF00",   # 6  Upper shoreface - 黄
    "#00CED1",   # 7  Distal mouth bar - 青
    "#4169E1",   # 8  Proximal mouth bar - 皇家蓝
    "#32CD32",   # 9  Tide-influenced - 酸橙绿
    "#ADFF2F",   # 10 Fluvial channel - 黄绿
    "#000000",   # 11 Coal - 黑
    "#DDA0DD",   # 12 Coastal plain fines - 梅红
    "#4B0082",   # 13 Marine mudstone - 靛
    "#D3D3D3",   # 14 Unclassified - 浅灰
]


# ================================================================
# 1. 加载数据
# ================================================================
def load_data(npz_path):
    print(f"[Load] Reading {npz_path}")
    data = np.load(npz_path)
    result = {k: data[k] for k in data.files}
    print(f"[Load] n_layers: {len(result['time'])}, "
          f"grid: {int(result['nrows'])}x{int(result['ncols'])}")
    return result


# ================================================================
# 2. 岩相分类 (文献 Table 3, 14 条规则, 优先级匹配)
# ================================================================
def classify_single(sc, sf, si, cl, dep):
    """
    对单个 cell 做岩相分类.
    参数:
      sc  : Sand_coarse 比例 (SED1)
      sf  : Sand_fine   比例 (SED2)
      si  : Silt        比例 (SED3)
      cl  : Clay        比例 (SED4)
      dep : Depth_of_deposition (m)
            正值 = 海平面以下 (水下沉积), 负值 = 海平面以上
            文献原表中 Depth_of_deposition 的正负号: 文献用负数表示海面以下
            (如 -82 到 -78 对应海相页岩, 深水区).
            本脚本的 dep = sealevel - top_before, 正值表示水下.
            为匹配文献规则, 需要转为负值比较: depth_lit = -dep
    返回: 0~14 的岩相编码
    """
    # 转为文献的负深度约定 (海面下 = 负)
    d = -dep
    sand = sc + sf
    fines = si + cl

    # Deep600 模型的现今保存体整体发生了较强构造沉降，绝对沉积水深
    # 会偏大。如果完全套用 Table 3 的绝对水深阈值，row 20 会被压成
    # lower shoreface / distal mouth bar / mudstone 几类。这里先用粒级组合
    # 对 70-180 m 水深的陆架-坡折楔体做相对环境分流，保留浅海体系内
    # 的砂坝、潮汐砂、滨面和泥质端元差异。
    if 70 <= dep <= 180:
        if cl >= 0.32:
            return 13 if dep >= 125 else 0
        if fines >= 0.48 and sf < 0.28:
            return 1 if dep < 120 else 0
        if sand >= 0.88 and sc >= 0.50:
            return 8
        if sand >= 0.82 and sf >= 0.32:
            return 9
        if sand >= 0.74:
            return 6 if dep < 115 else 5
        if sand >= 0.62 and si >= 0.12:
            return 7
        if sand >= 0.50:
            return 4
        if dep < 110 and sf >= 0.22:
            return 2
        if si >= 0.24 or cl >= 0.20:
            return 1 if dep < 125 else 0
        return 4

    # 优先级从浅到深, 从近源到远端
    # 另外加入一组 "楔形顶部砂质覆盖层" 的更宽松判别:
    # 对于中浅水、明显富砂且黏土低的单元, 不再一律落入 lower/middle shoreface,
    # 而是允许分散到 upper shoreface / tide-influenced / fluvial channel,
    # 这样更适合后续做孔隙度映射时保留楔体内部的非均质性。
    # (文献规则用 Or 连接, 会大量重叠; 用优先级取第一个匹配)

    # --- 陆上 / 海岸平原 ---
    # Code 10: Fluvial channel sandstones (陆上河道, d>=-2 到 d<=2)
    if (0.54 <= sc <= 0.56) or (0.27 <= sf <= 0.29) or \
       (0.19 <= si <= 0.21) or (-2 <= d <= 2):
        if d >= -5 and (sc >= 0.5 or sf >= 0.25):
            return 10

    # 楔形顶部较浅水、极富砂的通道/条带
    if -12 <= d <= 4 and sc >= 0.52 and sf >= 0.20 and cl <= 0.10:
        return 10

    # Code 12: Coastal plain fines
    if (0.26 <= si <= 0.48 or 0.26 <= cl <= 0.42) and (-18 <= d <= 8):
        return 12

    # 极浅水到海岸平原的混合细粒-细砂带:
    # 这些单元当前经常掉进未分类，但从环境上更接近海岸平原细粒
    # 或浅湾充填，而不是灰色未分类。
    if -20 <= d <= 10 and (si + cl) >= 0.38 and cl >= 0.12:
        if sf >= 0.24:
            return 1
        return 12

    # 浅部混合砂泥带: 常见于现今顶面附近，尽量不要落灰色未分类。
    if -25 <= d <= 4 and sf >= 0.22 and (si + cl) >= 0.18 and cl <= 0.34:
        if (si + cl) >= sf:
            return 1
        return 2

    # Code 11: Coal
    # 把煤限制在近岸/陆上, 避免深水细粒被误分成煤层。
    if cl > 0.42 and d >= -8:
        return 11

    # --- 海岸带 / 滨面 ---
    # Code 6: Upper shoreface
    if (0.48 <= sc <= 0.78 or 0.22 <= sf <= 0.38 or -15 <= d <= 5):
        if -15 <= d <= 5 and (sc + sf) >= 0.62 and cl <= 0.18:
            return 6

    if -25 <= d <= 5 and (sc + sf) >= 0.72 and sc >= 0.38 and cl <= 0.16:
        return 6

    # Code 3: Channel fill sandstone (河道充填, d=0~2)
    if (0.5 <= sc <= 0.68) or (0.23 <= sf <= 0.25) or \
       (0.17 <= si <= 0.18) or (0 <= d <= 2):
        if 0 <= d <= 2 and sc > 0.45:
            return 3

    # Code 9: Tide-influenced sandstones
    if (0.30 <= sf <= 0.42 or 0.18 <= si <= 0.40 or -22 <= d <= -2):
        if -22 <= d <= -2 and (sc + sf) >= 0.46 and 0.12 <= si <= 0.40:
            return 9

    # 楔形顶部砂-粉砂互层
    if -45 <= d <= -10 and 0.20 <= sf <= 0.40 and 0.10 <= si <= 0.34 and cl <= 0.18:
        if (sc + sf) >= 0.62:
            return 9

    # Code 2: Sandy shallow bay fill
    if (0.30 <= sc <= 0.58 or 0.20 <= sf <= 0.34 or -20 <= d <= -4):
        if -20 <= d <= -4 and (sc + sf) >= 0.45 and cl <= 0.25:
            return 2

    if -18 <= d <= 6 and sf >= 0.28 and (sc + sf) >= 0.42 and cl <= 0.26:
        return 2

    # Code 5: Middle shoreface
    if (0.22 <= sc <= 0.55 or 0.22 <= sf <= 0.36 or -55 <= d <= -15):
        if -55 <= d <= -15 and (sc + sf) >= 0.38 and cl <= 0.30:
            return 5

    # Code 8: Proximal mouth bar
    if (0.34 <= sc <= 0.70 or 0.18 <= sf <= 0.32 or -55 <= d <= -18):
        if -55 <= d <= -18 and (sc + sf) >= 0.52 and cl <= 0.18:
            return 8

    # Code 1: Muddy shallow bay fill
    if (0.10 <= sf <= 0.28 or 0.20 <= si <= 0.42 or 0.18 <= cl <= 0.38 or -45 <= d <= -15):
        if -45 <= d <= -15 and cl >= 0.18:
            return 1

    # --- 过渡带 / 下滨面 ---
    # Code 4: Lower shoreface
    if (0.12 <= sc <= 0.36 or 0.14 <= sf <= 0.30 or 0.18 <= si <= 0.46 or -115 <= d <= -40):
        if -115 <= d <= -40 and (sc + sf) >= 0.22:
            return 4

    # --- 深水 / 远端 ---
    # Code 7: Distal mouth bar
    if (0.12 <= sf <= 0.30 or 0.18 <= si <= 0.42 or -135 <= d <= -55):
        if -135 <= d <= -55 and (sc + sf) >= 0.15 and cl <= 0.38:
            return 7

    # Code 0: Marine shale
    if (0.06 <= sf <= 0.18 or 0.20 <= si <= 0.40 or 0.30 <= cl <= 0.55 or -170 <= d <= -110):
        if -170 <= d <= -110 and cl >= 0.26:
            return 0

    # Code 13: Marine mudstone
    if (0.30 <= sf <= 0.45) or (0.35 <= si <= 0.60) or \
       (0.35 <= cl <= 0.85) or (-220 <= d <= -130):
        if d <= -130:
            # Deep-water cells in the 600 m relief model can still be
            # sand-rich channel/mouth-bar deposits. Do not let depth alone
            # collapse those heterolithic packages into marine mudstone.
            if sand >= 0.58 and cl <= 0.22:
                return 7
            if sand >= 0.42 and si >= 0.16 and cl <= 0.30:
                return 4
            if sand >= 0.30 and fines <= 0.62:
                return 0
            return 13

    # --- 保底: 按主导粒级 + 深度兜底 ---
    # 这里对不满足严格规则的 cell 做兜底, 尽量减少未分类
    if d > 0:
        # 陆上
        if cl > 0.3 or si > 0.3:
            return 12
        if sc > 0.4:
            return 10
        if sf > 0.28:
            return 2
        return 12
    elif d >= -10:
        # 极浅水
        if sc > 0.4:
            return 6
        if sf > 0.28:
            return 2
        else:
            return 2
    elif d >= -60:
        # 中等水深
        if sc + sf > 0.45:
            return 5
        else:
            return 1
    elif d >= -120:
        # 较深水
        if sc + sf > 0.22:
            return 4
        else:
            return 7
    else:
        # 深水
        sand = sc + sf
        if sand >= 0.55 and cl <= 0.25:
            return 7
        if sand >= 0.38 and cl <= 0.35:
            return 4
        if si >= 0.28 and cl <= 0.45:
            return 0
        return 13

    # 最终保底: 对极少数混合粒级单元按深度分到最接近的浅海相。
    if d >= -25:
        return 2 if (sc + sf) >= (si + cl) else 1
    if d >= -90:
        return 5 if (sc + sf) >= 0.28 else 1
    if d >= -150:
        return 4 if (sc + sf) >= 0.18 else 7
    return 13


def classify_all(deposits):
    """
    对所有 cell 向量化分类.
    为了可读性, 用 for 循环逐层调用 classify_single.
    Shape: (n_layers, nrows, ncols)
    """
    n_layers = deposits["sed1"].shape[0]
    nrows = deposits["sed1"].shape[1]
    ncols = deposits["sed1"].shape[2]
    litho = np.full((n_layers, nrows, ncols), 14, dtype=np.int8)

    print(f"[Classify] Processing {n_layers * nrows * ncols:,} cells ...")
    thickness = deposits.get("preserved_thickness", deposits["thickness"])
    sed1 = deposits["sed1"]
    sed2 = deposits["sed2"]
    sed3 = deposits["sed3"]
    sed4 = deposits["sed4"]
    depth = deposits["depth_of_dep"]

    # 只对有沉积的 cell 分类 (thickness>0)
    for k in range(n_layers):
        if k % 10 == 0:
            print(f"[Classify] layer {k+1}/{n_layers}")
        for i in range(nrows):
            for j in range(ncols):
                if thickness[k, i, j] > 0:
                    litho[k, i, j] = classify_single(
                        sed1[k, i, j], sed2[k, i, j],
                        sed3[k, i, j], sed4[k, i, j],
                        depth[k, i, j]
                    )
                else:
                    litho[k, i, j] = 14   # 无沉积 = 未分类

    # 统计: 只统计现今保存体, 不把无沉积格子计入 14 号未分类。
    valid = thickness > 0
    valid_total = max(int(valid.sum()), 1)
    print("[Classify] Preserved lithofacies distribution:")
    for code in range(15):
        count = ((litho == code) & valid).sum()
        if count > 0:
            print(f"    {code:2d} {LITHOFACIES_NAMES[code]:30s}: "
                  f"{count:>10,} cells ({100*count/valid_total:.1f}%)")
    return litho


# ================================================================
# 3. 可视化 (与文献 Figure 7 对应)
# ================================================================
def plot_sediment_attributes(deposits, row_idx, output_dir):
    """
    文献 Figure 7a: 5 个分量图
    - 粗砂 / 细砂 / 粉砂 / 黏土 / 沉积水深
    按剖面 (row_idx 那一行) 展示, X-Z 空间视图.
    """
    n_layers = deposits["sed1"].shape[0]
    ncols = deposits["sed1"].shape[2]
    cellside = float(deposits["cellside"])
    x_axis = np.arange(ncols) * cellside / 1000   # km

    # 提取该 row 的所有数据
    top_before = deposits.get("preserved_base", deposits["top_before"])[:, row_idx, :]
    top_after  = deposits.get("preserved_top", deposits["top_after"])[:, row_idx, :]
    thickness  = deposits.get("preserved_thickness", deposits["thickness"])[:, row_idx, :]
    initial_top = deposits["top_before"][0, row_idx, :]
    final_top = deposits["top_after"][-1, row_idx, :]
    sed1 = deposits["sed1"][:, row_idx, :]
    sed2 = deposits["sed2"][:, row_idx, :]
    sed3 = deposits["sed3"][:, row_idx, :]
    sed4 = deposits["sed4"][:, row_idx, :]
    depth = deposits["depth_of_dep"][:, row_idx, :]
    final_surface = float(deposits["sealevel"][-1])
    upper_cap = build_upper_cap(final_top)
    depth_masked = np.where(thickness > 0, depth, np.nan)
    depth_vmax = float(np.nanpercentile(depth_masked, 95))
    depth_vmax = max(depth_vmax, 50.0)

    attributes = [
        ("Sand (coarse)",  sed1, "plasma", 0, 1),
        ("Sand (fine)",    sed2, "plasma", 0, 1),
        ("Silt",           sed3, "plasma", 0, 1),
        ("Clay",           sed4, "plasma", 0, 1),
        ("Depth of deposition (m)", depth, "Blues", 0, depth_vmax),
    ]

    fig, axes = plt.subplots(5, 1, figsize=(14, 18), sharex=True)

    for ax, (title, values, cmap_name, vmin, vmax) in zip(axes, attributes):
        cmap = plt.get_cmap(cmap_name)
        # 按每层画填充多边形
        for k in range(n_layers):
            for i in range(ncols):
                if thickness[k, i] > 0:
                    v = values[k, i]
                    # 归一化取色
                    v_norm = np.clip((v - vmin) / (vmax - vmin), 0, 1)
                    color = cmap(v_norm)
                    cell_cap = upper_cap[i]
                    z_bot = min(top_before[k, i], cell_cap)
                    z_top = min(top_after[k, i], cell_cap)
                    if z_top <= z_bot:
                        continue
                    ax.fill_between(
                        [x_axis[i] - cellside/2000,
                         x_axis[i] + cellside/2000],
                        z_bot, z_top,
                        color=color, linewidth=0, edgecolor="none"
                    )
        ax.set_ylabel("Elevation (m)")
        ax.set_title(title)
        visible_floor = float(np.min(np.minimum(top_before, top_after)))
        ax.set_ylim(visible_floor - 20.0, float(np.max(upper_cap)) + 5.0)
        ax.grid(True, alpha=0.3)
        # 色条
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin, vmax))
        sm.set_array([])
        plt.colorbar(sm, ax=ax, label=title)

    axes[-1].set_xlabel("X (km)")
    plt.suptitle(f"Sediment attributes — row {row_idx} (Figure 7a style)",
                 y=1.005, fontsize=14)
    plt.tight_layout()
    out = output_dir / "figure7a_sediment_attributes.png"
    plt.savefig(out, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"[Plot] Saved {out}")


def plot_lithofacies_section(deposits, litho, row_idx, output_dir):
    """
    文献 Figure 7b: 岩相分类剖面
    """
    n_layers = litho.shape[0]
    ncols = litho.shape[2]
    cellside = float(deposits["cellside"])
    x_axis = np.arange(ncols) * cellside / 1000

    top_before = deposits.get("preserved_base", deposits["top_before"])[:, row_idx, :]
    top_after  = deposits.get("preserved_top", deposits["top_after"])[:, row_idx, :]
    thickness  = deposits.get("preserved_thickness", deposits["thickness"])[:, row_idx, :]
    litho_row  = litho[:, row_idx, :]
    initial_top = deposits["top_before"][0, row_idx, :]
    final_top = deposits["top_after"][-1, row_idx, :]
    final_surface = float(deposits["sealevel"][-1])
    upper_cap = build_upper_cap(final_top)

    fig, ax = plt.subplots(figsize=(16, 7))

    # 每层每个 cell 画一个色块
    for k in range(n_layers):
        for i in range(ncols):
            if thickness[k, i] > 0:
                code = litho_row[k, i]
                color = LITHOFACIES_COLORS[code]
                cell_cap = upper_cap[i]
                z_bot = min(top_before[k, i], cell_cap)
                z_top = min(top_after[k, i], cell_cap)
                if z_top <= z_bot:
                    continue
                ax.fill_between(
                    [x_axis[i] - cellside/2000,
                     x_axis[i] + cellside/2000],
                    z_bot, z_top,
                    color=color, linewidth=0, edgecolor="none"
                )
    ax.axhline(y=final_surface, color="cyan", linestyle="--", linewidth=1, alpha=0.8,
               label=f"Final SL = {final_surface:.1f} m")
    ax.set_xlabel("X (km)")
    ax.set_ylabel("Elevation (m)")
    ax.set_title(f"Lithofacies classification — row {row_idx} (Figure 7b style)")
    visible_floor = float(np.min(np.minimum(top_before, top_after)))
    ax.set_ylim(visible_floor - 20.0, float(np.max(upper_cap)) + 5.0)
    ax.grid(True, alpha=0.3)

    # 图例
    legend_elements = []
    used_codes = np.unique(litho_row[thickness > 0])
    for code in used_codes:
        legend_elements.append(
            Rectangle((0, 0), 1, 1,
                      facecolor=LITHOFACIES_COLORS[code],
                      edgecolor="none",
                      label=f"{code}: {LITHOFACIES_NAMES[code]}")
        )
    ax.legend(handles=legend_elements,
              loc="center left", bbox_to_anchor=(1.01, 0.5),
              fontsize=9, title="Lithofacies")

    plt.tight_layout()
    out = output_dir / "figure7b_lithofacies_section.png"
    plt.savefig(out, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"[Plot] Saved {out}")


def plot_lithofacies_volume(deposits, litho, output_dir):
    """
    岩相体积占比柱状图 (全模型 3D).
    """
    # Keep the volume statistics consistent with the present-day preserved
    # section plots above; otherwise eroded historical deposits inflate the
    # Unclassified bin because they are no longer assigned a preserved facies.
    thickness = deposits.get("preserved_thickness", deposits["thickness"])
    cellside = float(deposits["cellside"])
    cell_area = cellside * cellside   # m^2

    volumes = np.zeros(15)
    for code in range(15):
        mask = (litho == code) & (thickness > 0)
        # 体积 = 厚度 × 面积
        volumes[code] = (thickness[mask] * cell_area).sum()

    total = volumes.sum()
    pct = 100 * volumes / max(total, 1)

    fig, ax = plt.subplots(figsize=(12, 6))
    codes = np.arange(15)
    bars = ax.bar(codes, pct, color=LITHOFACIES_COLORS, edgecolor="k", linewidth=0.5)
    ax.set_xticks(codes)
    ax.set_xticklabels([f"{c}\n{LITHOFACIES_NAMES[c]}" for c in codes],
                       rotation=45, ha="right", fontsize=9)
    ax.set_ylabel("Volume fraction (%)")
    ax.set_title(f"Present-day preserved lithofacies volume distribution (total = {total:.2e} m³)")
    ax.grid(True, alpha=0.3, axis="y")

    # 标值
    for bar, v in zip(bars, pct):
        if v > 0.1:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                    f"{v:.1f}%", ha="center", fontsize=8)

    plt.tight_layout()
    out = output_dir / "lithofacies_volume_bar.png"
    plt.savefig(out, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"[Plot] Saved {out}")


def save_litho_npz(litho, output_path):
    np.savez_compressed(output_path, lithofacies=litho)
    size_mb = output_path.stat().st_size / 1024**2
    print(f"[Save] Saved {output_path} ({size_mb:.1f} MB)")


# ================================================================
# 主流程
# ================================================================
def main():
    parser = argparse.ArgumentParser(description="Classify lithofacies from reconstructed stratigraphy.")
    parser.add_argument("--input", type=Path, default=INPUT_NPZ, help="reconstructed_data.npz path")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR, help="Directory for lithofacies outputs")
    parser.add_argument("--profile-row", type=int, default=PROFILE_ROW, help="Row index used for plots")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # 1. 加载
    deposits = load_data(args.input)

    # 2. 分类
    litho = classify_all(deposits)

    # 3. 保存岩相数据
    save_litho_npz(litho, args.output_dir / "lithofacies.npz")

    # 4. 可视化
    plot_sediment_attributes(deposits, args.profile_row, args.output_dir)
    plot_lithofacies_section(deposits, litho, args.profile_row, args.output_dir)
    plot_lithofacies_volume(deposits, litho, args.output_dir)

    print("\n[Done] All outputs in:", args.output_dir)


if __name__ == "__main__":
    main()
