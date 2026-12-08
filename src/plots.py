"""Фигуры для README и защиты. Все графики строятся по данным текущего запуска."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from .features import SHORT, VELOCITIES

plt.rcParams.update({"figure.facecolor": "white", "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False})
TEAL = "#006D77"
NAVY = "#19364B"

def save(fig, path):
    fig.savefig(path, dpi=160, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)

def correlations(matrix, path):
    fig, ax = plt.subplots(figsize=(10.2, 8), layout="constrained")
    masked = np.ma.array(matrix, mask=np.triu(np.ones(matrix.shape, dtype=bool), 1))
    im = ax.imshow(masked, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(SHORT)), SHORT, rotation=38, ha="right")
    ax.set_yticks(range(len(SHORT)), SHORT)
    ax.set_title("Какие признаки меняются вместе", fontsize=20, loc="left", color=NAVY, pad=18)
    for i in range(len(matrix)):
        for j in range(i + 1):
            v = matrix.iat[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                    color="white" if abs(v) > .58 else NAVY, fontsize=9)
    fig.colorbar(im, ax=ax, shrink=.74, label="Ранговая корреляция Спирмена")
    save(fig, path)

def profiles(medians, path):
    lo = medians.min()
    spread = (medians.max() - lo).replace(0, 1)
    scaled = (medians - lo) / spread
    cmap = LinearSegmentedColormap.from_list("profile", ["#F3F8F5", "#93CDC2", "#005C69"])
    fig, ax = plt.subplots(figsize=(12, 6), layout="constrained")
    ax.imshow(scaled, vmin=0, vmax=1, aspect="auto", cmap=cmap)
    ax.set_xticks(range(len(SHORT)), SHORT, rotation=27, ha="right")
    ax.set_yticks(range(len(medians)), medians.index)
    ax.set_ylabel("Класс модели")
    ax.set_title("Чем различаются девять режимов", loc="left", fontsize=20, pad=22, color=NAVY)
    for i in range(len(medians)):
        for j in range(len(SHORT)):
            value = medians.iat[i, j]
            digits = 4 if medians.columns[j] == "rate_Depth" else 2
            ax.text(j, i, f"{value:.{digits}f}", ha="center", va="center", fontsize=9,
                    color="white" if scaled.iat[i, j] > .76 else NAVY)
    fig.supxlabel("Числа — медианы. Чем темнее ячейка, тем выше медиана внутри столбца.", fontsize=10)
    save(fig, path)

def motion_example(signals, features, labels, blocks, path):
    # Этот отрезок разбирается в README. Для другого файла берём начало первого блока.
    start = pd.Timestamp("2026-05-07 08:45:00")
    if start not in labels.index:
        start = labels.index[0]
    idx = labels.loc[start:start + pd.Timedelta(minutes=5)].index
    idx = idx[blocks.loc[idx].to_numpy() == blocks.loc[start]]
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(11, 6.7),
                             gridspec_kw={"height_ratios": [1.35, 1.35, .9]}, layout="constrained")
    series = [signals.loc[idx, "TravelingBlockPosition"], features.loc[idx, VELOCITIES[0]]]
    for ax, values, title in zip(axes, series, ["Положение блока", "Скорость блока, ед./с"]):
        ax.plot(idx, values, color=TEAL, lw=2)
        ax.set_ylabel(title)
        ax.grid(axis="y", alpha=.2)
    axes[1].axhline(0, color="#637684", lw=.9, ls="--")
    axes[2].step(idx, labels.loc[idx], where="post", color="#A44724", lw=2)
    axes[2].set_yticks(sorted(labels.loc[idx].unique()))
    axes[2].set_ylabel("Класс")
    axes[2].set_xlabel("Время записи, ч:мин")
    axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    fig.suptitle(f"Движение талевого блока и смена меток  ·  {start:%d.%m.%Y}", fontsize=19, color=NAVY)
    save(fig, path)

def variants(summary, path):
    names = ["Базовые 10", "Без двух скоростей", "Без давления", "С двумя оконными"]
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.9), sharey=True, layout="constrained")
    for ax, col, title in zip(axes, ["changes", "single_timestamp_segments"],
                              ["Смены класса", "Сегменты из одной отметки"]):
        vals = summary[col].to_numpy()
        bars = ax.barh(names, vals, color=[TEAL] + ["#9BB8C1"] * 3)
        ax.bar_label(bars, padding=4)
        ax.set_xlim(0, max(vals) * 1.22)
        ax.set_title(title, fontsize=14, loc="left")
        ax.spines["bottom"].set_visible(False)
        ax.tick_params(axis="x", bottom=False, labelbottom=False)
    axes[0].invert_yaxis()
    fig.suptitle("Как набор признаков меняет дробность сегментации", fontsize=18, color=NAVY)
    save(fig, path)
