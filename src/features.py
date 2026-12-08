"""Подготовка телеметрии и построение признаков внутри непрерывных блоков."""
import numpy as np
import pandas as pd

LEVELS = ["HL", "ROP", "Load", "ManifoldPressure", "InletFlow", "Turn_rotor"]
POSITIONS = ["TravelingBlockPosition", "Depth"]
SENSORS = LEVELS + ["WedgePosition", "BitPosition"] + POSITIONS
VELOCITIES = ["rate_" + col for col in POSITIONS]
BASE = LEVELS + ["Wedge", "log_bit"] + VELOCITIES
EXTRA = ["block_speed_abs_30s", "pressure_std_30s"]
SHORT = ["HL", "ROP", "Load", "Давление", "Поток", "Ротор", "Скобы",
         "log долота", "v блока", "v глубины"]

def prepare(data):
    required = {"ID", "Time", *SENSORS}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"В таблице отсутствуют столбцы: {sorted(missing)}")
    if data.empty or data.ID.isna().any() or not data.ID.is_unique:
        raise ValueError("Нужна непустая таблица с уникальным ID для каждой строки.")
    data = data.copy()
    data["Time"] = pd.to_datetime(data.Time, errors="raise").astype("datetime64[ns]")
    if data.Time.isna().any():
        raise ValueError("Отсутствует время измерения.")
    data = data.sort_values(["Time", "ID"]).reset_index(drop=True)
    signals = data[SENSORS].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    invalid = signals.isna().sum().rename("invalid_cells")
    signals.index = pd.DatetimeIndex(data.Time)
    unique = signals.groupby(level=0).median()
    gap_seconds = unique.index.to_series().diff().dt.total_seconds()
    blocks = gap_seconds.gt(30).cumsum().rename("block")
    return data, unique, blocks, invalid, gap_seconds[gap_seconds.gt(30)]

def block_features(part):
    x = part.interpolate(method="time", limit_area="inside").ffill().bfill()
    if x.isna().any().any():
        raise ValueError(f"В блоке {x.index[0]} один из датчиков полностью отсутствует.")
    f = x[LEVELS].copy()
    f["Wedge"] = (x.WedgePosition >= 0.5).astype(float)
    f["log_bit"] = np.log1p(x.BitPosition.clip(lower=0))

    time = x.index.asi8 / 1e9
    past = np.maximum(0, np.searchsorted(time, time - 15, side="right") - 1)
    elapsed = time - time[past]
    for name in POSITIONS:
        values = x[name].to_numpy()
        f["rate_" + name] = np.divide(values - values[past], elapsed,
                                       out=np.zeros_like(time), where=elapsed > 0)

    # Дополнительный эксперимент использует доступные измерения за последние 30 с.
    f["block_speed_abs_30s"] = f[VELOCITIES[0]].abs().rolling("30s").mean()
    f["pressure_std_30s"] = x.ManifoldPressure.rolling("30s").std(ddof=0)
    steps = np.diff(time)
    weights = (np.r_[steps[0], steps] + np.r_[steps, steps[-1]]) / 2 if len(steps) else np.ones(1)
    return f, pd.Series(weights, index=x.index), x

def build_features(signals, blocks):
    parts = [block_features(part) for _, part in signals.groupby(blocks)]
    return tuple(pd.concat(series) for series in zip(*parts))
