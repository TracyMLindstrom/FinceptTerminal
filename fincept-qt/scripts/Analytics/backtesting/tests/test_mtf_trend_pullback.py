"""mtf_trend_pullback (Backtesting.py engine): the multi-timeframe trend pullback on synthetic 5-minute
bars. Offline and fixture-free: the bars are generated here, so the rules can be checked by construction."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
BTP_DIR = HERE.parent / 'backtestingpy'
if str(BTP_DIR) not in sys.path:
    sys.path.insert(0, str(BTP_DIR))

import btp_engine as E  # noqa: E402
import btp_strategies as ST  # noqa: E402

SID = 'mtf_trend_pullback'


def m5_bars(n=4000, seed=7):
    """An up leg, then a down leg, each with a slow wave so price keeps pulling back to the M15 EMA."""
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    half = n // 2
    drift = np.where(t < half, 0.02, -0.02)
    wave = 1.5 * np.sin(2 * np.pi * t / 90.0)
    close = 100.0 + np.cumsum(drift) + wave + rng.normal(0, 0.05, n)
    open_ = np.concatenate([[close[0]], close[:-1]])
    spread = np.abs(rng.normal(0, 0.08, n)) + 0.02
    high = np.maximum(open_, close) + spread
    low = np.minimum(open_, close) - spread
    idx = pd.date_range('2025-01-06 09:30', periods=n, freq='5min', tz='America/New_York')
    return pd.DataFrame({'Open': open_, 'High': high, 'Low': low, 'Close': close,
                         'Volume': np.full(n, 1000.0)}, index=idx)


def signals(frame, params=None):
    return ST.build_signals(SID, ST.TA.from_frame(frame), dict(ST.default_params(SID), **(params or {})))


def test_catalogue_entry_and_warmup():
    c = ST.catalog_entry(SID)
    assert c and c['category'] == 'Multi-Indicator'
    for p in c['parameters']:
        assert p['min'] <= p['default'] <= p['max'], p
    assert ST.constraint_ok(SID, ST.default_params(SID))
    assert not ST.constraint_ok(SID, dict(ST.default_params(SID), mtfFactor=12, htfFactor=4))
    assert ST.default_warmup(SID, ST.default_params(SID)) == 50 * 12 + 12
    assert ST.resolve(SID) == SID


def test_trades_with_the_h1_trend_only():
    f = m5_bars()
    sig = signals(f)
    half = len(f) // 2
    warm = ST.default_warmup(SID, ST.default_params(SID))
    assert not sig['e'][:warm].any() and not sig['x'][:warm].any()
    # Longs come from the up leg and shorts from the down leg (a little slack after the turn while the
    # H1 EMA rolls over).
    longs, shorts = np.flatnonzero(sig['e']), np.flatnonzero(sig['x'])
    assert len(longs) > 5 and len(shorts) > 5
    assert (longs < half + 400).all()
    assert (shorts > half).all()
    assert not (sig['e'] & sig['x']).any()
    assert not (sig['f'] & (sig['e'] | sig['x'])).any()          # a neutral H1 bias never enters
    assert np.isfinite(sig['sl'][longs]).all() and (sig['sl'][longs] > 0).all()


def test_signals_are_causal():
    f = m5_bars()
    full = signals(f)
    cut = 2500
    part = signals(f.iloc[:cut])
    for k in ('e', 'x', 'f'):
        assert np.array_equal(full[k][:cut], part[k]), k


def test_rejects_m15_factor_above_h1():
    with pytest.raises(ValueError):
        signals(m5_bars(800), {'mtfFactor': 12, 'htfFactor': 4})


def test_runs_in_the_library_with_stops():
    f = m5_bars()
    r = {'symbols': ['QQQ'], 'startDate': '2025-01-06', 'endDate': '2025-02-28', 'interval': '5m',
         'initialCapital': 100000, 'commission': 0.0, 'slippage': 0.0, 'leverage': 1,
         'positionSizing': 'percent', 'positionSizeValue': 100, 'allowShort': True,
         'benchmarkSymbol': 'QQQ', 'riskFreeRate': 0.0,
         'strategy': {'type': SID, 'params': ST.default_params(SID)}}
    spec = E.parse_request(r)
    frame = E.clean_frame(f, 'QQQ', [])
    ta = E.make_ta(frame)
    sig = ST.build_signals(spec.strategy, ta, spec.params)
    run = E.run_once(spec, E.make_backtest(spec, frame), sig, E.make_plan(spec, ta, E.ppy_of(frame)))
    trades = E.trades_from(run, frame, 'QQQ')
    sides = {t['side'] for t in trades}
    assert sides == {'long', 'short'}                            # long the up leg, short the down leg
    assert any(t['exitReason'] == 'stop_loss' for t in trades)   # the ATR stop is attached and can fire
    assert sum(t['pnl'] for t in trades) == pytest.approx(run.equity[-1] - run.equity[0], abs=1e-6)
