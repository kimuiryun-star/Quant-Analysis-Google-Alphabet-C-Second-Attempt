"""데이터 불러오기: 고정 스냅샷 또는 yfinance. 월말 가격, 무위험 수익률, 환율, 비교 종목."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

DAILY_FILE = "prices_daily.csv"
PEERS_FILE = "peers_monthly.csv"
RATES_FILE = "rates_fx_monthly.csv"


@dataclass
class Dataset:
    daily: pd.DataFrame          # 일간 수정종가 (index: Timestamp)
    monthly: pd.DataFrame        # 월말 수정종가 (index: 'YYYY-MM')
    rf: pd.Series                # 해당 월에 적용되는 월간 무위험 수익률 (전월 말 금리로 확정)
    usdkrw: pd.Series            # 월말 원/달러 환율
    peers: pd.DataFrame          # 비교 종목 월말 수정종가
    info: dict = field(default_factory=dict)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def month_end(daily: pd.DataFrame) -> pd.DataFrame:
    g = daily.groupby(daily.index.to_period("M")).last()
    g.index = g.index.astype(str)
    return g


def last_month_complete(daily_index: pd.DatetimeIndex) -> bool:
    """마지막 거래일이 그 달의 마지막 영업일 이후이면 완성된 달."""
    last = daily_index[-1]
    last_bday = (last + pd.offsets.BMonthEnd(0)).normalize()
    return last.normalize() >= last_bday


def _download_yf(tickers: list[str], interval: str) -> pd.DataFrame:
    import yfinance as yf

    raw = yf.download(tickers, period="max", interval=interval, auto_adjust=True, progress=False)["Close"]
    if isinstance(raw, pd.Series):
        raw = raw.to_frame(tickers[0])
    raw.index = pd.to_datetime(raw.index).tz_localize(None)
    return raw


def fetch_snapshot(cfg: dict, out_dir: Path) -> None:
    """yfinance로 받은 최신 데이터를 스냅샷 파일로 저장 (data.source: yfinance 일 때 사용)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tickers = cfg["core"]["tickers"]
    _download_yf(tickers, "1d").rename_axis("date").to_csv(out_dir / DAILY_FILE, float_format="%.6g")
    peers = sorted({t for names in cfg["universe"].values() for t in names} - set(tickers))
    pm = _download_yf(peers, "1mo")
    pm.index = pm.index.to_period("M").astype(str)
    pm.rename_axis("month").to_csv(out_dir / PEERS_FILE, float_format="%.6g")
    rx = _download_yf(["^IRX", "KRW=X"], "1mo")
    rx.index = rx.index.to_period("M").astype(str)
    rx = rx.rename(columns={"^IRX": "tbill_13w_pct", "KRW=X": "usdkrw"})
    rx.rename_axis("month").to_csv(out_dir / RATES_FILE, float_format="%.6g")


FX_BOUNDS = (500.0, 3000.0)   # 원/달러 환율로 불가능한 값 걸러내기


def clean_rates(rates: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """무료 데이터의 오류 처리: 범위를 벗어난 환율(예: 0.11)과 빠진 달을 앞뒤 값으로 선형 보간.
    고친 달 목록을 돌려줘서 실행 기록에 남긴다."""
    r = rates.copy()
    bad = ~r["usdkrw"].between(*FX_BOUNDS)
    fixed = list(r.index[bad])
    r.loc[bad, "usdkrw"] = float("nan")
    r["usdkrw"] = r["usdkrw"].interpolate(limit_direction="both")
    r["tbill_13w_pct"] = r["tbill_13w_pct"].interpolate(limit_direction="both")
    return r, fixed


def price_quality(daily: pd.DataFrame) -> dict:
    """가격 데이터 점검: 결측, 가장 큰 일간 변동, 같은 가격이 5일 이상 반복된 구간."""
    r = daily.pct_change()
    out = {}
    for t in daily.columns:
        biggest = r[t].abs().idxmax()
        stale = (daily[t].diff() == 0).astype(int).groupby((daily[t].diff() != 0).cumsum()).sum().max()
        out[t] = {"missing": int(daily[t].isna().sum()),
                  "max_abs_daily_return": round(float(r[t].abs().max()), 4),
                  "max_abs_daily_return_date": str(biggest.date()),
                  "longest_unchanged_run_days": int(stale)}
    return {"prices": out}


def load(cfg: dict, root: Path) -> Dataset:
    d = cfg["data"]
    snap = root / d["snapshot_dir"]
    if d["source"] == "yfinance":
        snap = root / "output" / "data_latest"
        fetch_snapshot(cfg, snap)

    files = {name: snap / name for name in (DAILY_FILE, PEERS_FILE, RATES_FILE)}
    daily = pd.read_csv(files[DAILY_FILE], index_col=0, parse_dates=True)[cfg["core"]["tickers"]]
    daily = daily.dropna(how="any")
    monthly = month_end(daily)

    dropped = None
    if d.get("drop_incomplete_last_month", True) and not last_month_complete(daily.index):
        dropped = monthly.index[-1]
        monthly = monthly.iloc[:-1]
        daily = daily[daily.index.to_period("M").astype(str) <= monthly.index[-1]]

    rates = pd.read_csv(files[RATES_FILE], index_col=0)
    rates.index = rates.index.astype(str).str[:7]
    rates = rates[~rates.index.duplicated(keep="last")].reindex(monthly.index)
    rates, fx_fixes = clean_rates(rates)
    quality = {"usdkrw_fixed_months": fx_fixes, **price_quality(daily)}
    if cfg["core"]["risk_free"] == "tbill":
        # 전월 말 13주 국채 금리(연 %) → 이번 달 월수익률. 첫 달은 같은 달 금리로 대체
        y = rates["tbill_13w_pct"].shift(1).fillna(rates["tbill_13w_pct"]) / 100
        rf = (1 + y) ** (1 / 12) - 1
    else:
        rf = pd.Series(0.0, index=monthly.index)
    rf.name = "rf"

    peers = pd.read_csv(files[PEERS_FILE], index_col=0)
    peers.index = peers.index.astype(str).str[:7]
    peers = peers[~peers.index.duplicated(keep="last")]
    peers = peers.join(monthly, how="right", rsuffix="_core")
    peers = peers[[c for c in peers.columns if not c.endswith("_core")]]

    info = {
        "source": d["source"],
        "loaded_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "files": {k: {"path": str(v.relative_to(root)), "sha256": sha256(v)} for k, v in files.items()},
        "daily_range": [str(daily.index[0].date()), str(daily.index[-1].date())],
        "monthly_range": [monthly.index[0], monthly.index[-1]],
        "dropped_incomplete_month": dropped,
        "quality": quality,
    }
    return Dataset(daily, monthly, rf, rates["usdkrw"], peers, info)


def write_manifest(path: Path, cfg: dict, info: dict) -> None:
    import platform
    from importlib.metadata import PackageNotFoundError, version

    pkgs = {}
    for p in ["pandas", "numpy", "scipy", "scikit-learn", "matplotlib", "pyyaml", "yfinance"]:
        try:
            pkgs[p] = version(p)
        except PackageNotFoundError:
            pkgs[p] = None
    path.write_text(json.dumps({"python": platform.python_version(), "packages": pkgs,
                                "data": info, "config": cfg}, ensure_ascii=False, indent=2))
