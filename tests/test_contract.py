"""
Parametre, kayıt yapısı ve doğrulayıcı testleri.

Çalıştırma:   python tests/test_contract.py        (pytest gerekmez)
         veya pytest -q tests/
"""
import math
import os
import sys
import tempfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from p16_contract import (  # noqa: E402
    DEPARTURE_SCHEMA, SCENARIOS, STATE_SCHEMA, VISITOR_SCHEMA, METRIC_KEYS,
    Params, Records, allocate_seats, load_records, replication_seeds,
    save_records, validate_records,
)
from p16_fixture import FIXTURE_EXPECTED, FIXTURE_LITTLE, fixture_records  # noqa: E402


def _copy(rec):
    return Records(rec.visitors.copy(), rec.departures.copy(), rec.state_log.copy(), dict(rec.meta))


def _integral(state, col, t_end):
    """∫_0^t_end col(t) dt; satır i'nin değeri [t_i, t_{i+1}) aralığında geçerli."""
    t = state["t"].to_numpy()
    y = state[col].to_numpy(dtype=float)
    t_next = np.append(t[1:], t[-1])
    lo, hi = np.minimum(t, t_end), np.minimum(t_next, t_end)
    return float(np.sum(y * (hi - lo)))


# ---------------------------------------------------------------- şema / fixture
def test_fixture_is_valid():
    assert validate_records(fixture_records()) == []


def test_fixture_dtypes_match_schema():
    r = fixture_records()
    for df, sch in ((r.visitors, VISITOR_SCHEMA), (r.departures, DEPARTURE_SCHEMA), (r.state_log, STATE_SCHEMA)):
        assert list(df.columns[: len(sch)]) == list(sch)
        for c, dt in sch.items():
            if dt != "object":
                assert str(df[c].dtype) == dt, (c, df[c].dtype)


def test_expected_keys_match_metric_keys():
    assert set(FIXTURE_EXPECTED) == set(METRIC_KEYS)


def test_fixture_expected_values_independently():
    """Elle hesaplanan değerleri bağımsız, basit bir hesapla teyit eder."""
    r = fixture_records()
    v, d, s, close = r.visitors, r.departures, r.state_log, r.close_time
    wait = np.where(v["status"] == "served", v["board_time"] - v["arrival_time"], v["depart_time"] - v["arrival_time"])
    v = v.assign(wait=wait, tis=v["depart_time"] - v["arrival_time"])
    R, P = v[v.vtype == "R"], v[v.vtype == "P"]
    got = {
        "wait_regular_served": R[R.status == "served"].wait.mean(),
        "wait_regular_abandoned": R[R.status == "abandoned"].wait.mean(),
        "wait_regular_all": R.wait.mean(),
        "wait_priority": P.wait.mean(),
        "abandonment_rate_pct": 100 * (R.status == "abandoned").mean(),
        "tis_regular_served": R[R.status == "served"].tis.mean(),
        "tis_regular_abandoned": R[R.status == "abandoned"].tis.mean(),
        "tis_regular_all": R.tis.mean(),
        "tis_priority": P.tis.mean(),
        "tis_all": v.tis.mean(),
        "avg_occupied_seats": (d.n_priority + d.n_regular).mean(),
        "load_factor_pct": 100 * (d.n_priority + d.n_regular).sum() / (len(d) * d.capacity.iloc[0]),
        "lq_regular": _integral(s, "Q_R", close) / close,
        "lq_priority": _integral(s, "Q_P", close) / close,
        "l_system": sum(_integral(s, c, close) for c in ("Q_R", "Q_P", "N_B")) / close,
        "throughput_by_close": int((v[v.status == "served"].depart_time <= close).sum()),
        "throughput_after_close": int((v[v.status == "served"].depart_time > close).sum()),
        "throughput_total": int((v.status == "served").sum()),
        "throughput_total_R": int((R.status == "served").sum()),
        "throughput_total_P": int((P.status == "served").sum()),
        "utilization_pct": 100 * _integral(s, "S", close) / close,
    }
    for k, exp in FIXTURE_EXPECTED.items():
        assert math.isclose(got[k], exp, rel_tol=1e-12, abs_tol=1e-12), (k, got[k], exp)
    # Little özdeşliği (tam çalışma)
    assert math.isclose(_integral(s, "Q_R", r.end_time), FIXTURE_LITTLE["int_Q_R_full"])
    assert math.isclose(R.wait.sum(), FIXTURE_LITTLE["sum_delay_R"])
    assert math.isclose(_integral(s, "Q_P", r.end_time), FIXTURE_LITTLE["int_Q_P_full"])
    assert math.isclose(P.wait.sum(), FIXTURE_LITTLE["sum_delay_P"])
    assert r.end_time == FIXTURE_LITTLE["end_time"]


# ---------------------------------------------------------------- A1 kuralı
def test_allocate_seats_examples():
    # Bölüm 3.1 tablosu (C=20, K=8)
    assert allocate_seats(12, 20, 20, 8) == (8, 12)
    assert allocate_seats(5, 20, 20, 8) == (5, 15)
    assert allocate_seats(2, 3, 20, 8) == (2, 3)     # 15 boş
    assert allocate_seats(12, 3, 20, 8) == (8, 3)    # 9 boş (sert quota)
    # opsiyonel overflow varyantı: boş koltuklar bekleyen priority'ye
    assert allocate_seats(12, 3, 20, 8, overflow=True) == (12, 3)


def test_allocate_seats_never_exceeds_limits():
    for C in (20, 30):
        for K in (4, 8, 12):
            for qp in range(0, 40):
                for qr in range(0, 40):
                    n_p, n_r = allocate_seats(qp, qr, C, K)
                    assert 0 <= n_p <= min(qp, K) and 0 <= n_r <= qr and n_p + n_r <= C


# ---------------------------------------------------------------- doğrulayıcı bozuk kaydı yakalar mı?
def _expect_error(rec, fragment):
    errs = validate_records(rec, strict=False)
    assert any(fragment in e for e in errs), (fragment, errs)


def test_validator_catches_quota_violation():
    r = _copy(fixture_records())
    r.meta["params"] = {**r.meta["params"], "quota": 1}
    r.departures["quota"] = 1
    _expect_error(r, "A1")


def test_validator_catches_abandoned_boarding():
    r = _copy(fixture_records())
    r.visitors.loc[2, "board_time"] = 5.0
    _expect_error(r, "abandoned ziyaretçi araca binmiş")


def test_validator_catches_priority_abandon():
    r = _copy(fixture_records())
    r.visitors.loc[1, "status"] = "abandoned"
    _expect_error(r, "priority ziyaretçi terk edemez")


def test_validator_catches_fcfs_violation():
    r = _copy(fixture_records())
    r.visitors.loc[0, "arrival_time"] = 3.2   # R#0 artık R#3'ten sonra gelmiş ama önce binmiş
    _expect_error(r, "FCFS")


def test_validator_catches_bad_transition():
    r = _copy(fixture_records())
    r.state_log.loc[5, "Q_R"] = 5
    _expect_error(r, "tutarsız")


def test_validator_catches_arrival_after_close():
    r = _copy(fixture_records())
    r.visitors.loc[6, "arrival_time"] = 9.5
    _expect_error(r, "close_time")


def test_validator_catches_missing_column():
    r = _copy(fixture_records())
    r.state_log = r.state_log.drop(columns=["N_B"])
    _expect_error(r, "eksik sütun 'N_B'")


# ---------------------------------------------------------------- senaryolar / params
def test_scenarios_match_pdf_factors():
    sec = lambda x: round(x * 60, 2)  # dk -> sn
    exp = {  # (quota, capacity, demand, regular ia sn, priority ia sn)
        "Baseline": (8, 20, 1.0, 20.0, 90.0),
        "Q4": (4, 20, 1.0, 20.0, 90.0),
        "Q12": (12, 20, 1.0, 20.0, 90.0),
        "C30": (8, 30, 1.0, 20.0, 90.0),
        "D0.8": (8, 20, 0.8, 25.0, 112.5),
        "D1.2": (8, 20, 1.2, 16.67, 75.0),
    }
    assert list(SCENARIOS) == list(exp)
    for name, (k, c, dm, ir, ip) in exp.items():
        p = SCENARIOS[name]
        assert (p.quota, p.capacity, p.demand_scale) == (k, c, dm)
        assert (sec(p.eff_ia_regular), sec(p.eff_ia_priority)) == (ir, ip)
        # OFAT: cycle, sabır, çalışma süresi hiçbir senaryoda değişmez
        assert (p.cycle_min, p.cycle_mode, p.cycle_max, p.mean_patience, p.close_time) == (4, 5, 7, 30, 600)
        assert p.overflow is False
    assert math.isclose(SCENARIOS["Baseline"].mean_cycle, 16 / 3)


def test_params_rejects_invalid():
    for bad in (dict(quota=21), dict(quota=0), dict(capacity=0), dict(demand_scale=0), dict(cycle_min=6)):
        try:
            Params(**bad)
        except ValueError:
            continue
        raise AssertionError(f"geçersiz Params kabul edildi: {bad}")


def test_seed_set_is_common():
    assert replication_seeds(3) == replication_seeds(3)
    assert len(set(replication_seeds(100))) == 100


def test_csv_roundtrip():
    r = fixture_records()
    with tempfile.TemporaryDirectory() as tmp:
        save_records(r, tmp)
        r2 = load_records(tmp)
    assert validate_records(r2) == []
    pd.testing.assert_frame_equal(r.visitors, r2.visitors, check_dtype=False)
    pd.testing.assert_frame_equal(r.state_log, r2.state_log, check_dtype=False)
    assert r2.meta == r.meta


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL  {name}: {exc!r}")
    print(f"\n{len(tests) - failed}/{len(tests)} test geçti")
    sys.exit(1 if failed else 0)
