import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.argv = sys.argv[:1]
from fetch_histdata import hist_to_utc


def conv(*times):
    return [str(t) for t in hist_to_utc(pd.Series(pd.to_datetime(list(times))))]


def test_winter_is_utc_minus_5():
    assert conv("2026-01-15 08:30") == ["2026-01-15 13:30:00"]


def test_summer_is_utc_minus_4():
    assert conv("2026-07-15 08:30") == ["2026-07-15 12:30:00"]


def test_switch_follows_eu_dates_not_us_dates():
    # US summer time starts 8 Mar 2026, EU summer time 29 Mar 2026
    assert conv("2026-03-20 12:00", "2026-03-30 12:00") == ["2026-03-20 17:00:00", "2026-03-30 16:00:00"]
    # EU summer time ends 25 Oct 2026, US summer time 1 Nov 2026
    assert conv("2026-10-23 12:00", "2026-10-26 12:00") == ["2026-10-23 16:00:00", "2026-10-26 17:00:00"]
