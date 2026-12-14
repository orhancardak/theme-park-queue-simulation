"""
p16_model -- SimPy modeli (Event Graph'ın uygulaması)
=====================================================

Theme Park Attraction with Regular and Priority Queues.
Kurallar: Bölüm 1 (varsayımlar A1-A12) ve Bölüm 2 (Event Graph).

Model HESAP YAPMAZ, yalnızca ham kayıt üretir:
    run_replication(params, seed) -> Records(visitors, departures, state_log, meta)

Event Graph düğümleri ↔ koddaki yerleri ↔ state_log.event:
    Initialization       -> run_replication başı              -> "init"
    Regular Arrival      -> Model.arrival_process("R")        -> "arrival_R"
    Priority Arrival     -> Model.arrival_process("P")        -> "arrival_P"
    Regular Abandonment  -> Model.abandonment_process         -> "abandon"
    Ride Start           -> Model._start_ride  (ride_process) -> "ride_start"
    Ride Completion      -> Model._complete_ride              -> "ride_end"
    Park Closing         -> Model.closing_process             -> "close"
    Ride Start --(iptal)--> Abandonment : binen regular'ın sabır süreci interrupt edilir.

Zaman birimi: dakika.
"""
from __future__ import annotations

from collections import deque
from typing import Deque, List, Optional

import numpy as np
import simpy

from p16_contract import (
    ABANDONED, EV_ABANDON, EV_ARRIVAL_P, EV_ARRIVAL_R, EV_CLOSE, EV_INIT,
    EV_RIDE_END, EV_RIDE_START, PRIORITY, REGULAR, SERVED, Params, Records,
    allocate_seats, build_records,
)

WAITING = "waiting"   # ara durum (kayda yazılmaz); sonuç: served / abandoned

# ---------------------------------------------------------------------------
# Aynı zamanlı olay önceliği (varsayım A3)
#   Ride Completion (1.) -> Ride Start (2.) -> Abandonment (3.) -> Arrival (4.)
# SimPy aynı andaki olayları (zaman, öncelik, planlanma sırası) ile işler ve
# kendi timeout'larında yalnızca NORMAL (=1) önceliğini kullanır. Bu yüzden
# zamanlanmış olaylar, açık öncelik değeri taşıyan PrioTimeout ile planlanır.
# Ride Start ayrı bir zamanlanmış olay değildir: Ride Completion'ın hemen
# ardından (aynı adımda) ya da boştaki araç uyandırıldığında NORMAL öncelikle
# çalışır; her iki durumda da aynı andaki Abandonment ve Arrival'dan önce gelir.
# ---------------------------------------------------------------------------
PRIO_RIDE_END = 2      # 1. Ride Completion (+ hemen ardından 2. Ride Start)
PRIO_ABANDON = 3       # 3. Abandonment
PRIO_ARRIVAL = 4       # 4. Arrival
PRIO_CLOSE = 5         # Park Closing: durum değiştirmez, en sona


class PrioTimeout(simpy.Timeout):
    """Öncelik değeri verilebilen Timeout.

    simpy.Timeout.__init__ ile aynı alanları kurar; tek fark env.schedule'a
    NORMAL yerine verilen önceliğin geçirilmesidir (simpy 4.x, events.Timeout).
    """

    def __init__(self, env: simpy.Environment, delay: float, priority: int):
        if delay < 0:
            raise ValueError(f"Negatif gecikme {delay}")
        self.env = env
        self.callbacks = []
        self._value = None
        self._delay = delay
        self._ok = True
        env.schedule(self, priority, delay)


# ---------------------------------------------------------------------------
# Rastgele sayılar
# ---------------------------------------------------------------------------
class Streams:
    """Modelin bütün rastgele girdileri -- kaynak başına AYRI akış (A8).

    SeedSequence(seed).spawn(4) ile dört bağımsız akış üretilir:
        regular_arrival, priority_arrival, patience, cycle
    Böylece bir kaynaktan çekilen sayılar diğerlerinin ne zaman çekildiğinden
    etkilenmez; aynı seed bütün senaryolarda aynı tekdüze (U) dizilerini verir (CRN).

    Bütün değişkenler TERS DÖNÜŞÜMLE üretilir: aynı U, senaryo parametresi değişse
    de "aynı" rastgele sonucu temsil eder. Örneğin talep ölçeği için
    ia = -taban_ort · ln(1-U) / demand_scale -- D0.8, Baseline ve D1.2
    aynı U dizisini kullanır, yalnızca ölçek farklıdır.
    """

    SOURCES = ("regular_arrival", "priority_arrival", "patience", "cycle")

    def __init__(self, params: Params, seed: Optional[int]):
        self.p = params
        children = np.random.SeedSequence(seed).spawn(len(self.SOURCES))
        self.g = {name: np.random.default_rng(ss) for name, ss in zip(self.SOURCES, children)}

    @staticmethod
    def _exp(u: float, mean: float) -> float:
        return -mean * float(np.log1p(-u))          # Exponential ters dönüşüm; u ∈ [0, 1)

    def interarrival(self, vtype: str) -> float:
        p = self.p
        if vtype == REGULAR:
            u, base = self.g["regular_arrival"].random(), p.mean_ia_regular
        else:
            u, base = self.g["priority_arrival"].random(), p.mean_ia_priority
        return self._exp(u, base) / p.demand_scale

    def patience(self) -> float:
        return self._exp(self.g["patience"].random(), self.p.mean_patience)

    def cycle(self) -> float:
        """Triangular(a=min, c=mode, b=max) ters dönüşüm."""
        p = self.p
        a, c, b = p.cycle_min, p.cycle_mode, p.cycle_max
        u = float(self.g["cycle"].random())
        if b == a:
            return a
        fc = (c - a) / (b - a)
        if u < fc:
            return a + float(np.sqrt(u * (b - a) * (c - a)))
        return b - float(np.sqrt((1 - u) * (b - a) * (b - c)))


# ---------------------------------------------------------------------------
# Ziyaretçi
# ---------------------------------------------------------------------------
class Visitor:
    """Bir ziyaretçinin bütün yaşam döngüsü."""

    __slots__ = ("visitor_id", "vtype", "arrival_time", "patience", "board_time",
                 "depart_time", "status", "ride_id", "patience_proc")

    def __init__(self, visitor_id: int, vtype: str, arrival_time: float, patience: Optional[float]):
        self.visitor_id = visitor_id
        self.vtype = vtype
        self.arrival_time = arrival_time
        self.patience = patience            # R: sabır süresi; P: None
        self.board_time: Optional[float] = None
        self.depart_time: Optional[float] = None
        self.status = WAITING
        self.ride_id: Optional[int] = None
        self.patience_proc: Optional[simpy.Process] = None

    def as_row(self) -> dict:
        return {k: getattr(self, k) for k in
                ("visitor_id", "vtype", "arrival_time", "patience", "board_time",
                 "depart_time", "status", "ride_id")}


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class Model:
    def __init__(self, env: simpy.Environment, params: Params, streams: Streams):
        self.env, self.p, self.rs = env, params, streams
        # --- durum değişkenleri (Event Graph: Q_R, Q_P, N_B, S, Open) ---
        self.q_regular: Deque[Visitor] = deque()
        self.q_priority: Deque[Visitor] = deque()
        self.on_board: List[Visitor] = []        # N_B = len(on_board)
        self.busy = 0                            # S
        self.open = True                         # Open
        self._wake: simpy.Event = env.event()    # boştaki araç bu olayı bekler
        # --- ham kayıtlar ---
        self.visitors: List[Visitor] = []
        self.departures: List[dict] = []
        self.state_log: List[dict] = []
        self._next_visitor_id = 0
        self._next_ride_id = 0

    # ----------------------------------------------------------------- kayıt
    def log(self, event: str, ref_id: Optional[int] = None) -> None:
        """Olaydan SONRAKİ durumu state_log'a yazar."""
        self.state_log.append(dict(
            t=self.env.now, event=event, ref_id=ref_id,
            Q_R=len(self.q_regular), Q_P=len(self.q_priority),
            N_B=len(self.on_board), S=self.busy,
        ))

    # ------------------------------------------------- Regular / Priority Arrival
    def arrival_process(self, vtype: str):
        """Gelişleri close_time'a kadar üretir: kenar koşulu {t + ia < T}."""
        while True:
            ia = self.rs.interarrival(vtype)
            if self.env.now + ia >= self.p.close_time:
                return                                   # zincir biter (Park Closing)
            yield PrioTimeout(self.env, ia, PRIO_ARRIVAL)
            patience = self.rs.patience() if vtype == REGULAR else None   # A8: geliş anında çekilir
            v = Visitor(self._next_visitor_id, vtype, self.env.now, patience)
            self._next_visitor_id += 1
            self.visitors.append(v)
            if vtype == REGULAR:
                self.q_regular.append(v)
                self.log(EV_ARRIVAL_R, v.visitor_id)
                v.patience_proc = self.env.process(self.abandonment_process(v))
            else:
                self.q_priority.append(v)
                self.log(EV_ARRIVAL_P, v.visitor_id)
            self._request_start()                        # kenar: Arrival -> Ride Start {S = 0}

    # ------------------------------------------------------ Regular Abandonment
    def abandonment_process(self, v: Visitor):
        """Sabır dolunca kuyruktan ayrılır; binerse Ride Start bu süreci interrupt eder."""
        try:
            # A3: aynı anda boarding ve abandonment -> boarding önce (PRIO_RIDE_END < PRIO_ABANDON)
            yield PrioTimeout(self.env, v.patience, PRIO_ABANDON)
        except simpy.Interrupt:
            return                                       # bindi: terk olayı iptal (Event Graph kesikli kenar)
        if v.status == WAITING:                          # yalnızca hâlâ bekliyorsa
            self.q_regular.remove(v)
            v.status, v.depart_time = ABANDONED, self.env.now
            self.log(EV_ABANDON, v.visitor_id)

    # ------------------------------------------------- Ride Start / Completion
    def _request_start(self) -> None:
        """Boştaki aracı uyandırır; zaten uyandırılmışsa ikinci çağrı etkisizdir."""
        if self.busy == 0 and not self._wake.triggered:
            self._wake.succeed()

    def ride_process(self):
        """Tek araç: kuyrukta biri varsa hemen kalkar (A2), yoksa ilk gelişi bekler."""
        while True:
            if not (self.q_regular or self.q_priority):
                self._wake = self.env.event()
                yield self._wake
                if not (self.q_regular or self.q_priority):
                    continue
            n_p, n_r = allocate_seats(len(self.q_priority), len(self.q_regular),
                                      self.p.capacity, self.p.quota,
                                      overflow=self.p.overflow)   # A1; overflow yalnızca duyarlılık analizi
            assert n_p + n_r > 0                         # quota ≥ 1 (A12) => kuyruk doluysa E > 0
            self._start_ride(n_p, n_r)
            yield PrioTimeout(self.env, self.rs.cycle(), PRIO_RIDE_END)   # D ~ Triangular(4, 5, 7)
            self._complete_ride()

    def _start_ride(self, n_p: int, n_r: int) -> None:
        now, rid = self.env.now, self._next_ride_id
        self._next_ride_id += 1
        boarded = [self.q_priority.popleft() for _ in range(n_p)] + \
                  [self.q_regular.popleft() for _ in range(n_r)]       # FCFS her kuyrukta
        for v in boarded:
            v.status, v.board_time, v.ride_id = SERVED, now, rid
            if v.patience_proc is not None and v.patience_proc.is_alive:
                v.patience_proc.interrupt()                           # iptal kenarı
        self.on_board, self.busy = boarded, 1
        self.departures.append(dict(ride_id=rid, start_time=now, end_time=None,
                                    n_priority=n_p, n_regular=n_r,
                                    capacity=self.p.capacity, quota=self.p.quota))
        self.log(EV_RIDE_START, rid)

    def _complete_ride(self) -> None:
        now = self.env.now
        dep = self.departures[-1]
        dep["end_time"] = now
        for v in self.on_board:
            v.depart_time = now
        self.on_board, self.busy = [], 0
        self.log(EV_RIDE_END, dep["ride_id"])
        # kenar: Ride Completion -> Ride Start {kuyrukta biri var}: ride_process döngüsü hemen devam eder

    # ------------------------------------------------------------ Park Closing
    def closing_process(self):
        yield PrioTimeout(self.env, self.p.close_time, PRIO_CLOSE)
        self.open = False                                # Open <- false; Q, N_B, S değişmez
        self.log(EV_CLOSE)


# ---------------------------------------------------------------------------
# Tek replication
# ---------------------------------------------------------------------------
def run_replication(params: Params, seed: Optional[int], scenario: Optional[str] = None,
                    *, validate: bool = False, streams: Optional["Streams"] = None) -> Records:
    """Bir park gününü (terminating, warm-up yok; A4) simüle eder ve ham kayıtları döndürür.

    env.run(until=600) KULLANILMAZ: gelişler 600. dakikada durur, sistem
    boşalana kadar hizmet sürer (A5). Simülasyon sonu = son kayıtlı olay.

    validate=True: kayıtlar Ek B'deki validate_records ile denetlenir (Ek B yüklendikten sonra).
    streams: yalnızca testler için -- aynı arayüze sahip sabit değerli bir akış verilebilir.
    """
    env = simpy.Environment()
    m = Model(env, params, streams if streams is not None else Streams(params, seed))
    m.log(EV_INIT)
    env.process(m.arrival_process(REGULAR))
    env.process(m.arrival_process(PRIORITY))
    env.process(m.ride_process())
    env.process(m.closing_process())
    env.run()            # olay kalmayınca biter: kuyruklar boş, araç boşta, gelişler bitmiş

    if m.q_regular or m.q_priority or m.busy or m.open:
        raise RuntimeError("Simülasyon sistem boşalmadan bitti (bitiş koşulu sağlanmadı)")
    rec = build_records([v.as_row() for v in m.visitors], m.departures, m.state_log,
                        params=params, seed=seed, scenario=scenario)
    if validate:
        from p16_contract import validate_records
        validate_records(rec)
    return rec
