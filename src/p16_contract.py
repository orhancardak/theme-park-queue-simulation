"""
p16_contract -- Parametreler, senaryolar ve kayıt yapısı
========================================================

Model ile analiz arasındaki ortak arayüz:

    run_replication(params, seed) -> Records      (SimPy modeli, Bölüm 3.2)
    compute_metrics(records)      -> dict         (performans ölçütleri, Bölüm 3.3)
    plot_replication / animasyon  <- records.state_log

Temel ilke: SimPy modeli hesap yapmaz, yalnızca HAM KAYIT üretir
(ziyaretçi tablosu, kalkış tablosu, olay günlüğü). Bütün göstergeler,
grafikler ve animasyon bu kayıtlardan türetilir.

Zaman birimi her yerde DAKİKADIR.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

CONTRACT_VERSION = "1.1"   # quota ≥ 1 (K = 0 tanımsız: priority ziyaretçi hiç binemez)

# ---------------------------------------------------------------------------
# 1) PARAMETRELER  (PDF, Project 16)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Params:
    """Bir senaryonun tüm girdi parametreleri (birim: dakika).

    PDF değerleri varsayılandır. Talep ölçeği (demand_scale) her iki geliş
    oranını aynı katsayıyla çarpar; bu yüzden etkin interarrival ortalaması
    = taban ortalama / demand_scale.
    """

    quota: int = 8                       # K: departure başına priority'ye en fazla verilecek koltuk (A1); 1 ≤ K ≤ C
    capacity: int = 20                   # C: araçtaki koltuk sayısı
    demand_scale: float = 1.0            # 0.8 / 1.0 / 1.2
    mean_ia_regular: float = 20.0 / 60.0   # PDF: 20 sn  -> 0.3333 dk (taban, ölçeklenmemiş)
    mean_ia_priority: float = 90.0 / 60.0  # PDF: 90 sn  -> 1.5 dk    (taban, ölçeklenmemiş)
    cycle_min: float = 4.0               # Triangular(4, 5, 7) dk: yükleme + yolculuk + boşaltma
    cycle_mode: float = 5.0
    cycle_max: float = 7.0
    mean_patience: float = 30.0          # regular sabrı ~ Exponential(ortalama 30 dk)
    close_time: float = 600.0            # park çalışma süresi: 10 saat
    overflow: bool = False               # A1 opsiyonel duyarlılık varyantı; ANA SONUÇLARDA False

    def __post_init__(self) -> None:
        errs = []
        if not (isinstance(self.capacity, (int, np.integer)) and self.capacity >= 1):
            errs.append("capacity >= 1 tam sayı olmalı")
        if not (isinstance(self.quota, (int, np.integer)) and 1 <= self.quota <= self.capacity):
            # K = 0: priority ziyaretçi hiç hizmet alamaz, sistem boşalamaz (v1.1)
            errs.append("1 <= quota <= capacity olmalı")
        if not self.demand_scale > 0:
            errs.append("demand_scale > 0 olmalı")
        if not (self.mean_ia_regular > 0 and self.mean_ia_priority > 0):
            errs.append("interarrival ortalamaları > 0 olmalı")
        if not (0 <= self.cycle_min <= self.cycle_mode <= self.cycle_max and self.cycle_max > 0):
            errs.append("0 <= cycle_min <= cycle_mode <= cycle_max olmalı")
        if not self.mean_patience > 0:
            errs.append("mean_patience > 0 olmalı")
        if not self.close_time > 0:
            errs.append("close_time > 0 olmalı")
        if errs:
            raise ValueError("Geçersiz Params: " + "; ".join(errs))

    # --- türetilmiş değerler (model ve rapor aynı sayıyı kullansın diye) ---
    @property
    def eff_ia_regular(self) -> float:
        """Etkin regular interarrival ortalaması (dk) = taban / demand_scale."""
        return self.mean_ia_regular / self.demand_scale

    @property
    def eff_ia_priority(self) -> float:
        """Etkin priority interarrival ortalaması (dk) = taban / demand_scale."""
        return self.mean_ia_priority / self.demand_scale

    @property
    def mean_cycle(self) -> float:
        """Triangular ortalaması (a+m+b)/3; baseline'da 16/3 ≈ 5.333 dk."""
        return (self.cycle_min + self.cycle_mode + self.cycle_max) / 3.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Params":
        return cls(**dict(d))

    def with_(self, **changes: Any) -> "Params":
        """Tek faktör değiştirerek yeni senaryo üretmek için (OFAT)."""
        return replace(self, **changes)


BASELINE = Params()

# OFAT -- her senaryoda yalnızca bir faktör Baseline'dan farklıdır (PDF faktörleri).
SCENARIOS: Dict[str, Params] = {
    "Baseline": BASELINE,
    "Q4": BASELINE.with_(quota=4),
    "Q12": BASELINE.with_(quota=12),
    "C30": BASELINE.with_(capacity=30),          # cycle süresi DEĞİŞMEZ
    "D0.8": BASELINE.with_(demand_scale=0.8),
    "D1.2": BASELINE.with_(demand_scale=1.2),
}
SCENARIO_ORDER: List[str] = list(SCENARIOS)

# Deney grupları -- faktör etkisi tabloları bu gruplara göre kurulur
EXPERIMENTS: Dict[str, List[str]] = {
    "Deney 1: Quota": ["Q4", "Baseline", "Q12"],
    "Deney 2: Capacity": ["Baseline", "C30"],
    "Deney 3: Demand": ["D0.8", "Baseline", "D1.2"],
}

# ---------------------------------------------------------------------------
# 2) SABİTLER: ziyaretçi türleri, durumlar, olaylar
# ---------------------------------------------------------------------------

REGULAR, PRIORITY = "R", "P"
VTYPES = (REGULAR, PRIORITY)

SERVED, ABANDONED = "served", "abandoned"
STATUSES = (SERVED, ABANDONED)

# state_log olay türleri (Event Graph düğümleriyle birebir)
EV_INIT = "init"              # t=0 başlangıç durumu (A4: sistem boş)
EV_ARRIVAL_R = "arrival_R"    # Regular Arrival
EV_ARRIVAL_P = "arrival_P"    # Priority Arrival
EV_ABANDON = "abandon"        # Regular Abandonment (yalnızca gerçekten terk edilirse yazılır)
EV_RIDE_START = "ride_start"  # Ride Start (Boarding)
EV_RIDE_END = "ride_end"      # Ride Completion
EV_CLOSE = "close"            # Park Closing (t = close_time), durum değişmez
EVENTS = (EV_INIT, EV_ARRIVAL_R, EV_ARRIVAL_P, EV_ABANDON, EV_RIDE_START, EV_RIDE_END, EV_CLOSE)

# ---------------------------------------------------------------------------
# 3) TABLO ŞEMALARI
#    Sütun adı -> pandas dtype. Fazladan sütun eklenebilir (ileri uyumluluk),
#    zorunlu sütunlar silinemez/yeniden adlandırılamaz.
# ---------------------------------------------------------------------------

VISITOR_SCHEMA: Dict[str, str] = {
    "visitor_id": "int64",      # 0,1,2,... geliş sırasına göre (iki tür birlikte), replication içinde tekil
    "vtype": "object",          # "R" | "P"
    "arrival_time": "float64",  # kuyruğa giriş anı; 0 <= t < close_time
    "patience": "float64",      # R: çekilen sabır süresi (dk); P: NaN  [iz kontrolü + animasyon için]
    "board_time": "float64",    # served: ride_start anı; abandoned: NaN
    "depart_time": "float64",   # served: ride completion anı; abandoned: terk anı (= arrival + patience)
    "status": "object",         # "served" | "abandoned"
    "ride_id": "Int64",         # served: bindiği departure; abandoned: <NA>
}

DEPARTURE_SCHEMA: Dict[str, str] = {
    "ride_id": "int64",         # 0,1,2,... kalkış sırası
    "start_time": "float64",    # Ride Start (boarding) anı
    "end_time": "float64",      # Ride Completion anı = start_time + cycle
    "n_priority": "int64",      # binen priority sayısı (<= quota, A1 sert sınır)
    "n_regular": "int64",       # binen regular sayısı
    "capacity": "int64",        # o kalkıştaki koltuk sayısı (C)
    "quota": "int64",           # o kalkıştaki priority quota (K)
}

STATE_SCHEMA: Dict[str, str] = {
    "t": "float64",             # olay zamanı
    "event": "object",          # EVENTS'ten biri
    "ref_id": "Int64",          # arrival/abandon: visitor_id; ride_start/end: ride_id; init/close: <NA>
    "Q_R": "int64",             # olaydan SONRAKİ regular kuyruk uzunluğu
    "Q_P": "int64",             # olaydan SONRAKİ priority kuyruk uzunluğu
    "N_B": "int64",             # olaydan SONRA araçtaki kişi sayısı
    "S": "int64",               # olaydan SONRA araç durumu: 0 boşta / 1 meşgul
}

# ---------------------------------------------------------------------------
# 4) Records: run_replication'ın dönüş tipi
# ---------------------------------------------------------------------------


@dataclass
class Records:
    """Tek bir replication'ın ham kayıtları.

    visitors   : ziyaretçi başına 1 satır (0..close_time'da gelen HERKES; A6 ZB tabanı)
    departures : kalkış başına 1 satır (kapanış sonrası kalkışlar dahil; A7 DB tabanı)
    state_log  : olay başına 1 satır, durum olaydan SONRAKİ değerdir.
                 Satır i'deki durum [t_i, t_{i+1}) aralığında geçerlidir (sağdan
                 sürekli basamak fonksiyonu). Aynı t'de birden çok satır olabilir;
                 sıfır genişlikli aralıklar integrale katkı yapmaz.
    meta       : contract_version, scenario, seed, params (dict), close_time, end_time
    """

    visitors: pd.DataFrame
    departures: pd.DataFrame
    state_log: pd.DataFrame
    meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def params(self) -> Params:
        return Params.from_dict(self.meta["params"])

    @property
    def close_time(self) -> float:
        return float(self.meta["close_time"])

    @property
    def end_time(self) -> float:
        return float(self.meta["end_time"])

    def __repr__(self) -> str:  # notebook'ta kısa özet
        return (
            f"Records(scenario={self.meta.get('scenario')!r}, seed={self.meta.get('seed')}, "
            f"visitors={len(self.visitors)}, departures={len(self.departures)}, "
            f"events={len(self.state_log)}, end_time={self.meta.get('end_time')})"
        )


def _coerce(df: pd.DataFrame, schema: Mapping[str, str], name: str) -> pd.DataFrame:
    missing = [c for c in schema if c not in df.columns]
    if missing:
        raise ValueError(f"{name}: eksik sütun(lar) {missing}")
    df = df.copy()
    for col, dt in schema.items():
        if dt == "object":
            df[col] = df[col].astype(object)
        else:
            df[col] = df[col].astype(dt)
    extra = [c for c in df.columns if c not in schema]
    return df[list(schema) + extra].reset_index(drop=True)


def empty_frame(schema: Mapping[str, str]) -> pd.DataFrame:
    return _coerce(pd.DataFrame({c: [] for c in schema}), schema, "empty")


def build_records(
    visitor_rows: Sequence[Mapping[str, Any]],
    departure_rows: Sequence[Mapping[str, Any]],
    state_rows: Sequence[Mapping[str, Any]],
    *,
    params: Params,
    seed: Optional[int] = None,
    scenario: Optional[str] = None,
) -> Records:
    """Liste-of-dict kayıtlarından şemaya uygun Records üretir.

    Model simülasyon boyunca satırları listelere ekler ve sonunda bunu
    çağırır; dtype'lar ve sütun sırası burada garanti edilir.
    """

    def frame(rows, schema, name):
        if len(rows) == 0:
            return empty_frame(schema)
        df = pd.DataFrame(list(rows))
        for c in ("ride_id", "ref_id"):
            if c in schema and c in df.columns:
                df[c] = df[c].map(lambda v: pd.NA if v is None or (isinstance(v, float) and math.isnan(v)) else v)
        if "patience" in schema and "patience" in df.columns:
            df["patience"] = df["patience"].map(lambda v: np.nan if v is None else v)
        if "board_time" in schema and "board_time" in df.columns:
            df["board_time"] = df["board_time"].map(lambda v: np.nan if v is None else v)
        return _coerce(df, schema, name)

    vis = frame(visitor_rows, VISITOR_SCHEMA, "visitors").sort_values("visitor_id", kind="stable")
    dep = frame(departure_rows, DEPARTURE_SCHEMA, "departures").sort_values("ride_id", kind="stable")
    st = frame(state_rows, STATE_SCHEMA, "state_log")  # olay sırası korunur, YENİDEN SIRALANMAZ
    end_time = float(st["t"].iloc[-1]) if len(st) else 0.0
    meta = {
        "contract_version": CONTRACT_VERSION,
        "scenario": scenario,
        "seed": seed,
        "params": params.to_dict(),
        "close_time": float(params.close_time),
        "end_time": end_time,
    }
    return Records(vis.reset_index(drop=True), dep.reset_index(drop=True), st, meta)


# ---------------------------------------------------------------------------
# 5) run_replication ARAYÜZÜ (gerçekleştirme: Bölüm 3.2)
# ---------------------------------------------------------------------------
#
#   def run_replication(params: Params, seed: int, scenario: str | None = None) -> Records
#
#   * Bir replication = bir park günü (terminating, warm-up yok; A4).
#   * Aynı (params, seed) -> birebir aynı Records (A8, tekrarlanabilirlik).
#   * Replication i'nin seed'i bütün senaryolarda aynıdır (CRN; A8).
#     Önerilen seed seti: seed_i = BASE_SEED + i  (i = 0..n-1).
#   * Kayıtlar Ek B'deki validate_records ile denetlenir.
#
BASE_SEED = 331_016


def replication_seeds(n: int, base_seed: int = BASE_SEED) -> List[int]:
    """Bütün senaryolarda kullanılacak ortak seed seti (CRN, A8)."""
    return [base_seed + i for i in range(n)]


def replay_queues(rec: Records):
    """Kuyrukları state_log'u OLAY SIRASIYLA oynatarak yeniden kurar.

    Zaman karşılaştırması yerine satır sırası kullanılır; böylece aynı anda olan
    olaylar (ör. t=6'da ride_start ve ardından abandon) doğru sırayla işlenir.

    Döndürür:
      snapshots : {ride_id: (priority_kuyruğu, regular_kuyruğu)} -- kalkıştan HEMEN önce,
                  FCFS sırasıyla visitor_id listeleri
      fcfs_ok   : {ride_id: bool} -- binenler kuyruğun başındakiler mi
      errors    : hata mesajları (FCFS ihlali, kuyruk uzunluğu uyuşmazlığı, kuyrukta
                  olmayan ziyaretçinin terk etmesi)
    """
    from collections import deque

    vtype = dict(zip(rec.visitors["visitor_id"], rec.visitors["vtype"]))
    served = rec.visitors[rec.visitors["status"] == SERVED]
    riders = {int(r): list(g["visitor_id"]) for r, g in served.groupby("ride_id")}
    q = {REGULAR: deque(), PRIORITY: deque()}
    snapshots, fcfs_ok, errors = {}, {}, []
    for row in rec.state_log.itertuples(index=False):
        e, ref = row.event, (None if pd.isna(row.ref_id) else int(row.ref_id))
        if e == EV_ARRIVAL_R:
            q[REGULAR].append(ref)
        elif e == EV_ARRIVAL_P:
            q[PRIORITY].append(ref)
        elif e == EV_ABANDON:
            if ref in q[REGULAR]:
                q[REGULAR].remove(ref)
            else:
                errors.append(f"replay: t={row.t:.4f} terk eden {ref} regular kuyrukta değil")
        elif e == EV_RIDE_START:
            snapshots[ref] = (list(q[PRIORITY]), list(q[REGULAR]))
            ok = True
            for vt in (PRIORITY, REGULAR):
                got = [i for i in riders.get(ref, []) if vtype[i] == vt]
                head = list(q[vt])[:len(got)]
                if set(got) != set(head):
                    ok = False
                    errors.append(f"replay: ride {ref} {vt} kuyruğunda FCFS ihlali "
                                  f"(kuyruk başı {head}, binen {sorted(got)})")
                for i in got:
                    if i in q[vt]:
                        q[vt].remove(i)
            fcfs_ok[ref] = ok
        if (len(q[REGULAR]), len(q[PRIORITY])) != (row.Q_R, row.Q_P):
            errors.append(f"replay: t={row.t:.4f} '{e}' sonrası kuyruk uzunlukları state_log ile uyuşmuyor "
                          f"(oynatma R={len(q[REGULAR])}, P={len(q[PRIORITY])}; kayıt R={row.Q_R}, P={row.Q_P})")
    return snapshots, fcfs_ok, errors


# ---------------------------------------------------------------------------
# 6) A1 koltuk kuralı -- saf fonksiyon
#    Burada yer alır çünkü hem model hem doğrulayıcı aynı kuralı kullanır.
# ---------------------------------------------------------------------------


def allocate_seats(q_p: int, q_r: int, capacity: int, quota: int, *, overflow: bool = False) -> tuple:
    """Bir kalkışta kaç priority ve kaç regular ziyaretçinin bineceğini döndürür.

    A1 (ana kural, overflow=False):
        n_P = min(Q_P, K)            # priority: quota'ya kadar (SERT üst sınır)
        n_R = min(Q_R, C - n_P)      # kalan koltuklar regular kuyruğa
        boş = C - n_P - n_R          # kalan koltuk boş gider
    overflow=True (yalnızca opsiyonel duyarlılık analizi): boş kalan koltuklar
    bekleyen priority ziyaretçilere verilir.

    Döndürür: (n_P, n_R)
    """
    if min(q_p, q_r) < 0 or capacity < 1 or not 0 <= quota <= capacity:
        raise ValueError("allocate_seats: geçersiz girdi")
    n_p = min(q_p, quota)
    n_r = min(q_r, capacity - n_p)
    if overflow:
        n_p += min(q_p - n_p, capacity - n_p - n_r)
    return n_p, n_r


# ---------------------------------------------------------------------------
# 7) Diske yazma / okuma (CSV + meta.json)
# ---------------------------------------------------------------------------


def save_records(rec: Records, folder: str) -> None:
    """Records'u bir klasöre CSV + meta.json olarak yazar."""
    os.makedirs(folder, exist_ok=True)
    rec.visitors.to_csv(os.path.join(folder, "visitors.csv"), index=False)
    rec.departures.to_csv(os.path.join(folder, "departures.csv"), index=False)
    rec.state_log.to_csv(os.path.join(folder, "state_log.csv"), index=False)
    with open(os.path.join(folder, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(rec.meta, f, ensure_ascii=False, indent=2)


def load_records(folder: str) -> Records:
    """save_records ile yazılmış klasörü dtype'ları koruyarak okur."""
    def read(name, schema):
        df = pd.read_csv(os.path.join(folder, name), keep_default_na=True)
        return _coerce(df, schema, name)

    with open(os.path.join(folder, "meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    return Records(
        read("visitors.csv", VISITOR_SCHEMA),
        read("departures.csv", DEPARTURE_SCHEMA),
        read("state_log.csv", STATE_SCHEMA),
        meta,
    )


# ---------------------------------------------------------------------------
# 8) Metrik anahtarları (compute_metrics çıktısı, Bölüm 3.3)
#    Kısaltmalar: [ZB] ziyaretçi bazlı (0-600 dk'da gelenler), [DB] kalkış bazlı
#    (tüm kalkışlar), [ZM] zaman ortalaması (0-600 dk penceresi).
# ---------------------------------------------------------------------------

METRIC_KEYS: Dict[str, str] = {
    "wait_regular_served": "Regular served wait (dk) [ZB]",
    "wait_regular_abandoned": "Regular abandoned wait (dk) [ZB, A11: terk yoksa NaN]",
    "wait_regular_all": "Regular wait - all (dk) [ZB]",
    "wait_priority": "Priority wait (dk) [ZB]",
    "abandonment_rate_pct": "Abandonment rate (%) [ZB]",
    "tis_regular_served": "Avg time in system - regular served (dk) [ZB]",
    "tis_regular_abandoned": "Avg time in system - regular abandoned (dk) [ZB, A11]",
    "tis_regular_all": "Avg time in system - regular all (dk) [ZB]",
    "tis_priority": "Avg time in system - priority (dk) [ZB]",
    "tis_all": "Avg time in system - all visitors (dk) [ZB]",
    "avg_occupied_seats": "Average occupied seats per departure [DB, A7]",
    "load_factor_pct": "Ride load factor (%) [DB, A7]",
    "lq_regular": "Regular queue length, time-avg [ZM 0-close]",
    "lq_priority": "Priority queue length, time-avg [ZM 0-close]",
    "l_system": "Time-avg number in system (Q_R+Q_P+N_B) [ZM 0-close]",
    "throughput_by_close": "Throughput - ride completion <= close [A10]",
    "throughput_after_close": "Throughput - ride completion > close [A10]",
    "throughput_total": "Total throughput [A10]",
    "throughput_total_R": "Total throughput - regular",
    "throughput_total_P": "Total throughput - priority",
    "utilization_pct": "Ride utilization (%) [ZM 0-close]",
}


# ---------------------------------------------------------------------------
# DOĞRULAYICI -- kayıtların model kurallarına uyduğunu denetler (Ek B)
# ---------------------------------------------------------------------------

_TOL = 1e-9


def validate_records(rec: Records, *, strict: bool = True) -> List[str]:
    """Records'un şemaya ve model kurallarına uyduğunu kontrol eder.

    Kontroller: şema/dtype, A1 koltuk kuralı (sert quota), kapasite, FCFS
    (state_log olay sırasıyla, eşzamanlı terk dahil; bkz. replay_queues),
    tek araç (kalkışlar çakışmaz), her ziyaretçinin tek sonucu, terk edenin
    binmemesi, priority'de terk olmaması, kapanıştan sonra geliş olmaması,
    state_log'daki her geçişin olay türüyle tutarlı olması, başlangıç ve
    bitiş koşulları (A4/A5).

    strict=True ise hata varsa ValueError fırlatır; aksi halde hata listesini döndürür.
    """
    E: List[str] = []
    meta = rec.meta or {}
    for k in ("contract_version", "params", "close_time", "end_time"):
        if k not in meta:
            E.append(f"meta: '{k}' eksik")
    if E:
        return _finish(E, strict)
    try:
        p = Params.from_dict(meta["params"])
    except Exception as exc:  # noqa: BLE001
        return _finish([f"meta.params geçersiz: {exc}"], strict)
    close = float(meta["close_time"])

    # --- şema ---
    for df, schema, name in (
        (rec.visitors, VISITOR_SCHEMA, "visitors"),
        (rec.departures, DEPARTURE_SCHEMA, "departures"),
        (rec.state_log, STATE_SCHEMA, "state_log"),
    ):
        for col, dt in schema.items():
            if col not in df.columns:
                E.append(f"{name}: eksik sütun '{col}'")
            elif dt != "object" and str(df[col].dtype) != dt:
                E.append(f"{name}.{col}: dtype {df[col].dtype}, beklenen {dt}")
    if E:
        return _finish(E, strict)

    v, d, s = rec.visitors, rec.departures, rec.state_log

    # --- visitors ---
    if not v["visitor_id"].is_unique:
        E.append("visitors: visitor_id tekil değil")
    if not v["vtype"].isin(VTYPES).all():
        E.append("visitors: vtype yalnızca 'R'/'P' olabilir")
    if not v["status"].isin(STATUSES).all():
        E.append("visitors: status yalnızca 'served'/'abandoned' olabilir")
    if ((v["arrival_time"] < 0) | (v["arrival_time"] >= close)).any():
        E.append("visitors: geliş zamanı [0, close_time) dışında (kapanıştan sonra geliş olamaz)")
    isR, isP = v["vtype"] == REGULAR, v["vtype"] == PRIORITY
    served, aband = v["status"] == SERVED, v["status"] == ABANDONED
    if (isP & aband).any():
        E.append("visitors: priority ziyaretçi terk edemez (yalnızca regular renege eder)")
    if v.loc[isR, "patience"].isna().any() or (v.loc[isR, "patience"] < 0).any():
        E.append("visitors: her regular ziyaretçinin patience değeri olmalı (>= 0)")
    if v.loc[isP, "patience"].notna().any():
        E.append("visitors: priority ziyaretçinin patience değeri NaN olmalı")
    sv = v[served]
    if sv["board_time"].isna().any() or sv["ride_id"].isna().any():
        E.append("visitors: served ziyaretçide board_time ve ride_id dolu olmalı")
    if ((sv["board_time"] < sv["arrival_time"] - _TOL) | (sv["depart_time"] < sv["board_time"] - _TOL)).any():
        E.append("visitors: served için arrival <= board <= depart olmalı")
    av = v[aband]
    if av["board_time"].notna().any() or av["ride_id"].notna().any():
        E.append("visitors: abandoned ziyaretçi araca binmiş görünüyor (board_time/ride_id dolu)")
    if (np.abs(av["depart_time"] - (av["arrival_time"] + av["patience"])) > 1e-7).any():
        E.append("visitors: abandoned için depart_time = arrival_time + patience olmalı")
    if len(sv):
        # Served regular, sabrı dolmadan (ya da tam sınırda; A3) binmiş olmalı
        svR = sv[sv["vtype"] == REGULAR]
        if ((svR["board_time"] - svR["arrival_time"]) > svR["patience"] + 1e-7).any():
            E.append("visitors: sabrı dolmuş regular ziyaretçi araca binmiş (A3 ihlali)")

    # FCFS: her kuyrukta, binenlerin binme sırası geliş sırasını izler
    for vt in VTYPES:
        x = sv[sv["vtype"] == vt].sort_values(["arrival_time", "visitor_id"])
        if (np.diff(x["board_time"].to_numpy()) < -_TOL).any():
            E.append(f"visitors: {vt} kuyruğunda FCFS ihlali (sonra gelen önce binmiş)")

    # --- departures ---
    if len(d):
        if list(d["ride_id"]) != list(range(len(d))):
            E.append("departures: ride_id 0..n-1 ardışık olmalı")
        if (d["end_time"] <= d["start_time"]).any():
            E.append("departures: end_time > start_time olmalı")
        if (d["start_time"].to_numpy()[1:] < d["end_time"].to_numpy()[:-1] - _TOL).any():
            E.append("departures: tek araç var; bir cycle bitmeden yenisi başlamış")
        if not p.overflow and (d["n_priority"] > d["quota"]).any():
            # overflow=True (opsiyonel duyarlılık varyantı) boş koltukları priority'ye verebilir
            E.append("departures: n_priority > quota (A1 sert sınır ihlali)")
        if ((d["n_priority"] + d["n_regular"]) > d["capacity"]).any():
            E.append("departures: kapasite aşıldı")
        if ((d["n_priority"] + d["n_regular"]) < 1).any():
            E.append("departures: boş kalkış var (A2: araç en az 1 kişiyle kalkar)")
        if ((d["capacity"] != p.capacity) | (d["quota"] != p.quota)).any():
            E.append("departures: capacity/quota meta.params ile uyuşmuyor")
        cyc = d["end_time"] - d["start_time"]
        if ((cyc < p.cycle_min - 1e-7) | (cyc > p.cycle_max + 1e-7)).any():
            E.append("departures: cycle süresi [cycle_min, cycle_max] dışında")
        # ziyaretçi tablosuyla çapraz kontrol
        cnt = sv.groupby(["ride_id", "vtype"]).size().unstack(fill_value=0)
        cnt = cnt.reindex(index=d["ride_id"], columns=list(VTYPES), fill_value=0)
        if not np.array_equal(cnt[PRIORITY].to_numpy(), d["n_priority"].to_numpy()) or not np.array_equal(
            cnt[REGULAR].to_numpy(), d["n_regular"].to_numpy()
        ):
            E.append("departures: n_priority/n_regular, visitors tablosundaki binenlerle uyuşmuyor")
        dd = d.set_index("ride_id")
        if len(sv) and sv["ride_id"].notna().all():
            rid = sv["ride_id"].astype("int64")
            if not rid.isin(dd.index).all():
                E.append("visitors: var olmayan ride_id'ye atıf")
            else:
                if (np.abs(sv["board_time"].to_numpy() - dd.loc[rid, "start_time"].to_numpy()) > _TOL).any():
                    E.append("visitors: board_time, bindiği kalkışın start_time'ı olmalı")
                if (np.abs(sv["depart_time"].to_numpy() - dd.loc[rid, "end_time"].to_numpy()) > _TOL).any():
                    E.append("visitors: served depart_time, bindiği kalkışın end_time'ı olmalı")
    elif served.any():
        E.append("departures boş ama served ziyaretçi var")

    # --- state_log ---
    if len(s) == 0:
        E.append("state_log boş")
        return _finish(E, strict)
    if not s["event"].isin(EVENTS).all():
        E.append(f"state_log: bilinmeyen olay türü {sorted(set(s['event']) - set(EVENTS))}")
    if (np.diff(s["t"].to_numpy()) < -_TOL).any():
        E.append("state_log: zaman azalmayan sırada olmalı")
    first, last = s.iloc[0], s.iloc[-1]
    if not (first["event"] == EV_INIT and first["t"] == 0 and first[["Q_R", "Q_P", "N_B", "S"]].sum() == 0):
        E.append("state_log: ilk satır t=0'da boş sistemli 'init' olmalı (A4)")
    if (s["event"] == EV_INIT).sum() != 1:
        E.append("state_log: tam olarak bir 'init' satırı olmalı")
    if last[["Q_R", "Q_P", "N_B", "S"]].sum() != 0:
        E.append("state_log: son satırda sistem boş olmalı (kuyruklar temizlenir, A5)")
    if abs(float(last["t"]) - float(meta["end_time"])) > _TOL:
        E.append("meta.end_time, state_log'un son zamanı olmalı")
    if float(meta["end_time"]) < close - _TOL:
        E.append("meta.end_time < close_time olamaz")
    closes = s[s["event"] == EV_CLOSE]
    if len(closes) != 1 or abs(float(closes["t"].iloc[0]) - close) > _TOL:
        E.append("state_log: t=close_time'da tam olarak bir 'close' satırı olmalı")
    if ((s[["Q_R", "Q_P", "N_B"]] < 0).any().any()) or (~s["S"].isin([0, 1])).any():
        E.append("state_log: negatif sayım veya S ∉ {0,1}")
    if (s["N_B"] > p.capacity).any():
        E.append("state_log: N_B kapasiteyi aşıyor")
    if ((s["S"] == 0) & (s["N_B"] > 0)).any() or ((s["S"] == 1) & (s["N_B"] == 0)).any():
        E.append("state_log: S ile N_B tutarsız (S=0 ⇔ N_B=0)")

    # olay sayıları ↔ diğer tablolar
    ev = s["event"].value_counts()
    checks = {
        EV_ARRIVAL_R: int(isR.sum()),
        EV_ARRIVAL_P: int(isP.sum()),
        EV_ABANDON: int(aband.sum()),
        EV_RIDE_START: len(d),
        EV_RIDE_END: len(d),
    }
    for e_name, expected in checks.items():
        if int(ev.get(e_name, 0)) != expected:
            E.append(f"state_log: '{e_name}' sayısı {int(ev.get(e_name, 0))}, beklenen {expected}")

    # her geçiş olay türüyle tutarlı mı? (durum makinesi kontrolü)
    dep_by_id = d.set_index("ride_id") if len(d) else None
    arr_after_close = s[s["event"].isin([EV_ARRIVAL_R, EV_ARRIVAL_P]) & (s["t"] >= close)]
    if len(arr_after_close):
        E.append("state_log: kapanıştan sonra geliş olayı var")
    cols = ["Q_R", "Q_P", "N_B", "S"]
    prev = s[cols].to_numpy()[:-1]
    cur = s[cols].to_numpy()[1:]
    evs = s["event"].to_numpy()[1:]
    refs = s["ref_id"].to_numpy()[1:]
    ts = s["t"].to_numpy()[1:]
    bad = 0
    for i in range(len(evs)):
        (qr0, qp0, nb0, s0), (qr1, qp1, nb1, s1), e = prev[i], cur[i], evs[i]
        ok = True
        if e == EV_ARRIVAL_R:
            ok = (qr1, qp1, nb1, s1) == (qr0 + 1, qp0, nb0, s0)
        elif e == EV_ARRIVAL_P:
            ok = (qr1, qp1, nb1, s1) == (qr0, qp0 + 1, nb0, s0)
        elif e == EV_ABANDON:
            ok = (qr1, qp1, nb1, s1) == (qr0 - 1, qp0, nb0, s0)
        elif e == EV_CLOSE:
            ok = (qr1, qp1, nb1, s1) == (qr0, qp0, nb0, s0)
        elif e == EV_RIDE_END:
            ok = s0 == 1 and (qr1, qp1, nb1, s1) == (qr0, qp0, 0, 0)
        elif e == EV_RIDE_START:
            ok = s0 == 0 and s1 == 1 and (qr0 + qp0) > 0
            if ok and dep_by_id is not None and not pd.isna(refs[i]) and int(refs[i]) in dep_by_id.index:
                row = dep_by_id.loc[int(refs[i])]
                n_p, n_r = int(row["n_priority"]), int(row["n_regular"])
                ok = (qr1, qp1, nb1) == (qr0 - n_r, qp0 - n_p, n_p + n_r) and abs(row["start_time"] - ts[i]) <= _TOL
                # A1 koltuk kuralı: kalkış anındaki kuyruklara göre
                exp_p, exp_r = allocate_seats(int(qp0), int(qr0), p.capacity, p.quota, overflow=p.overflow)
                if (n_p, n_r) != (exp_p, exp_r):
                    E.append(
                        f"state_log: ride {int(refs[i])} koltuk dağıtımı A1'e uymuyor "
                        f"(Q_P={qp0}, Q_R={qr0} -> beklenen P={exp_p}, R={exp_r}; bulunan P={n_p}, R={n_r})"
                    )
            else:
                ok = False if dep_by_id is not None else ok
        if not ok:
            bad += 1
            if bad <= 5:
                E.append(f"state_log: satır {i + 1} ('{e}', t={ts[i]:.4f}) geçişi tutarsız: {tuple(prev[i])} -> {tuple(cur[i])}")
    if bad > 5:
        E.append(f"state_log: ... toplam {bad} tutarsız geçiş")

    # Kuyrukları state_log olay sırasıyla yeniden oynat: her kalkışta FCFS (eşzamanlı terk dahil)
    if not E:
        _, fcfs_ok, replay_errors = replay_queues(rec)
        E.extend(replay_errors[:5])
        if len(replay_errors) > 5:
            E.append(f"replay: ... toplam {len(replay_errors)} hata")

    return _finish(E, strict)


def _finish(errors: List[str], strict: bool) -> List[str]:
    if errors and strict:
        raise ValueError("Veri sözleşmesi ihlali:\n  - " + "\n  - ".join(errors))
    return errors
