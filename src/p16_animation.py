"""Kayıtlardan üretilen animasyon (bonus). Simülasyonu yeniden çalıştırmaz,
yalnızca state_log / visitors / departures tablolarını okur."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import rc_context
from matplotlib.patches import Circle, Rectangle, FancyBboxPatch, Wedge
from matplotlib.animation import FuncAnimation

# t anındaki durum: kuyruklardaki, araçtaki, hizmeti bitmiş ve terk etmiş ziyaretçiler
def get_dashboard_state(records, t):
    v = records.visitors

    waiting = v[
        (v["arrival_time"] <= t) &
        (v["depart_time"] > t) &
        (v["board_time"].isna() |
         (v["board_time"] > t))
    ]

    regular = waiting[waiting["vtype"] == "R"]
    priority = waiting[waiting["vtype"] == "P"]

    onboard = v[
        (v["board_time"] <= t) &
        (v["depart_time"] > t)
    ]

    served = v[
        (v["status"] == "served") &
        (v["depart_time"] <= t)
    ]

    abandoned = v[
        (v["status"] == "abandoned") &
        (v["depart_time"] <= t)
    ]

    return regular, priority, onboard, served, abandoned
    
SEAT_SIZE = 0.56

BG = "#081426"
PANEL = "#12233B"
BORDER = "#294664"

BLUE = "#38A5FF"
ORANGE = "#FFB347"
GREEN = "#45E6A8"
RED = "#FF536B"
WHITE = "#F1F5F9"
MUTED = "#94A9C4"


def panel(ax, x, y, w, h, edge=BORDER):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.08,rounding_size=0.18",
        facecolor=PANEL,
        edgecolor=edge,
        linewidth=1.5
    ))


# Bir kuyruğu (regular/priority) bekleyen ziyaretçi noktalarıyla çizer
def draw_queue(ax, visitors, t, x, y, color, title):
    panel(ax, x, y, 7, 3.1, color)

    ax.text(
        x + 0.25, y + 2.7,
        f"{title}  |  {len(visitors)}",
        color=color, fontsize=11,
        fontweight="bold"
    )

    visitors = visitors.sort_values(
        ["arrival_time", "visitor_id"]
    )

    for i, visitor in enumerate(
        visitors.head(40).itertuples()
    ):
        px = x + 0.45 + (i % 10) * 0.66
        py = y + 2.1 - (i // 10) * 0.48

        ax.add_patch(Circle(
            (px, py), 0.14,
            facecolor=color,
            edgecolor="none"
        ))

        if visitor.vtype == "R":
            remaining = np.clip(
                1 - (t - visitor.arrival_time)
                / visitor.patience,
                0, 1
            )

            ax.add_patch(Wedge(
                (px, py), 0.21,
                90, 90 + 360 * remaining,
                width=0.035,
                facecolor=GREEN if remaining > 0.25
                else RED
            ))

    if len(visitors) > 40:
        ax.text(
            x + 6.7, y + 0.15,
            f"+{len(visitors) - 40}",
            color=WHITE, ha="right",
            fontweight="bold"
        )
        
# Bir senaryonun paneli: kuyruklar, araç koltukları, tur ilerlemesi ve sayaçlar
def draw_scenario(ax, records, config, t, title, accent):
    ax.clear()
    ax.set_facecolor(BG)
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 12)
    ax.set_aspect("equal")
    ax.axis("off")

    r, p, b, s, a = get_dashboard_state(records, t)

    panel(ax, 0.2, 0.2, 15.6, 11.5, accent)

    ax.text(
        0.7, 11.1, title,
        color=accent, fontsize=16,
        fontweight="bold"
    )

    # Anlık istatistikler
    stats = [
        ("REGULAR", len(r), BLUE),
        ("PRIORITY", len(p), ORANGE),
        ("ON RIDE", len(b), WHITE),
        ("SERVED", len(s), GREEN),
        ("ABANDONED", len(a), RED)
    ]

    for i, (label, value, color) in enumerate(stats):
        x = 0.6 + i * 3

        panel(ax, x, 8.9, 2.7, 1.6)

        ax.text(
            x + 1.35, 10.05, label,
            color=MUTED, fontsize=8,
            ha="center"
        )

        ax.text(
            x + 1.35, 9.25, str(value),
            color=color, fontsize=19,
            fontweight="bold", ha="center"
        )

    # Kuyruklar
    draw_queue(
        ax, r, t, 0.6, 5.2,
        BLUE, "REGULAR QUEUE"
    )

    draw_queue(
        ax, p, t, 0.6, 1.6,
        ORANGE, "FAST PASS"
    )

    # Tur ilerlemesi
    active = records.departures[
        (records.departures["start_time"] <= t) &
        (records.departures["end_time"] > t)
    ]

    progress = 0

    if not active.empty:
        ride = active.iloc[0]

        denom = ride["end_time"] - ride["start_time"]
        if denom > 0:
            progress = (t - ride["start_time"]) / denom

    progress = float(np.clip(progress, 0.0, 1.0))
    cx, cy = 11.7, 5.1

    ax.add_patch(Circle(
        (cx, cy), 3.5,
        facecolor=BG,
        edgecolor=accent,
        linewidth=2
    ))

    # Önce priority koltukları
    types = (
        ["P"] * int((b["vtype"] == "P").sum()) +
        ["R"] * int((b["vtype"] == "R").sum())
    )

    for i in range(config.capacity):

        angle = (
            2 * np.pi * i / config.capacity
            + 2 * np.pi * progress
        )

        x = cx + 2.9 * np.cos(angle)
        y = cy + 2.9 * np.sin(angle)

        color = BG

        if i < len(types):
            color = ORANGE if types[i] == "P" else BLUE

        ax.plot(
            [cx, x], [cy, y],
            color=BORDER, zorder=2
        )

        ax.add_patch(FancyBboxPatch(
            (x - SEAT_SIZE / 2, y - SEAT_SIZE / 2),
            SEAT_SIZE, SEAT_SIZE,
            boxstyle="round,pad=0.02,rounding_size=0.12",
            facecolor=color,
            edgecolor=ORANGE if i < config.quota else MUTED,
            linewidth=1.8,
            zorder=3
        ))

    ax.add_patch(Circle(
        (cx, cy), 1.35,
        facecolor=PANEL,
        edgecolor=accent,
        zorder=4
    ))

    ax.text(
        cx, cy + 0.5, "ATTRACTION",
        color=MUTED, ha="center",
        fontsize=9, zorder=5
    )

    ax.text(
        cx, cy,
        f"{len(b)}/{config.capacity}",
        color=WHITE, ha="center",
        fontsize=20, fontweight="bold",
        zorder=5
    )

    ax.text(
        cx, cy - 0.6,
        f"Quota: {config.quota}",
        color=ORANGE, ha="center",
        fontsize=10, zorder=5
    )

    # İlerleme çubuğu
    ax.add_patch(Rectangle(
        (8.5, 0.9), 6.4, 0.16,
        facecolor=BORDER
    ))

    ax.add_patch(Rectangle(
        (8.5, 0.9), 6.4 * progress, 0.16,
        facecolor=GREEN
    ))

    ax.text(
        11.7, 0.5,
        f"Cycle progress: {progress:.0%}",
        color=GREEN, ha="center", fontsize=9
    )

# Senaryo panelinin durum yazısı (PARK OPEN / DRAIN MODE / SIMULATION COMPLETE), sıradan vazgeçenlerin
# çıkışı (EXIT +n) ve kapanıştan sonra girişin kapandığını gösteren işaret
def draw_effects(ax, records, config, t):

    if t < config.close_time:
        status = "PARK OPEN"
        color = GREEN

    elif t < records.meta["end_time"]:
        status = "DRAIN MODE"
        color = ORANGE

    else:
        status = "SIMULATION COMPLETE"
        color = MUTED

    ax.text(
        15.2, 11.1, status,
        color=color,
        fontsize=9,
        fontweight="bold",
        ha="right",
        zorder=10
    )

    v = records.visitors

    leaving = v[
        (v["status"] == "abandoned") &
        (v["depart_time"] <= t) &
        (v["depart_time"] > t - 0.8)
    ]

    for i, visitor in enumerate(
        leaving.head(10).itertuples()
    ):
        progress = (t - visitor.depart_time) / 0.8

        x = 1 + i * 0.6
        y = 5.0 - progress * 0.35

        ax.add_patch(Circle(
            (x, y), 0.13,
            facecolor=RED,
            alpha=1 - progress,
            zorder=10
        ))

    if len(leaving) > 0:
        ax.text(
            7.4, 4.85,
            f"EXIT +{len(leaving)}",
            color=RED,
            fontsize=8,
            ha="right",
            zorder=10
        )

    if t >= config.close_time:
        ax.add_patch(Rectangle(
            (0.6, 1.6), 7, 6.7,
            facecolor="#94A3B8",
            alpha=0.12,
            zorder=8
        ))

        ax.text(
            4.1, 0.8,
            "ENTRANCE CLOSED",
            color=RED,
            fontsize=10,
            fontweight="bold",
            ha="center",
            zorder=10
        )


# İki senaryonun gün boyu grafiği: koltuk doluluğu (%) ya da sıra uzunluğunun 10 dakikalık ortalaması;
# beyaz dikey çizgi animasyonun o anki zamanı, kırmızı noktalı çizgi 600. dk
def draw_chart_v2(ax, column, title, t, rec, params, rec_d12, params_d12, end_time):
    ax.clear()
    ax.set_facecolor(PANEL)

    for records, config, color, label in [
        (rec, params, BLUE, "Baseline"),
        (rec_d12, params_d12, "#A78BFA", "D1.2")
    ]:
        states = records.state_log.drop_duplicates(
            subset="t", keep="last"
        ).sort_values("t")

        times = states["t"].to_numpy()

        if column == "N_B":
            ax.step(
                times,
                states[column] / config.capacity * 100,
                where="post",
                color=color,
                label=label
            )
        else:
            grid = np.arange(0, end_time, 0.1)

            idx = np.searchsorted(
                times, grid, side="right"
            ) - 1

            values = states[column].to_numpy()[
                np.maximum(idx, 0)
            ]

            avg = pd.Series(values).rolling(
                100, min_periods=1
            ).mean()

            ax.plot(
                grid, avg,
                color=color,
                linewidth=1.8,
                label=label
            )

    ax.set_title(title, color=WHITE,
                 fontsize=14, fontweight="bold")

    ax.set_xlim(0, end_time)
    ax.set_xlabel("Time (min)", color=MUTED)
    ax.tick_params(colors=MUTED, labelsize=11)
    ax.grid(alpha=0.12)

    for spine in ax.spines.values():
        spine.set_color(BORDER)

    if column == "N_B":
        ax.set_ylim(0, 105)

    ax.legend(
        facecolor=PANEL,
        labelcolor=WHITE,
        fontsize=10
    )

    ax.axvline(params.close_time, color=RED, linestyle=":")

    return ax.axvline(
        t, color=WHITE, linestyle="--"
    )


def build_dashboard(rec, params, rec_d12, params_d12):
    """Kayıtlardan paneli kurar; (figure, güncelleme fonksiyonu, senaryo eksenleri) döndürür."""
    for records, config in ((rec, params), (rec_d12, params_d12)):
        if config != records.params:
            raise ValueError("Params must match records.params")
    seed = rec.meta["seed"]
    if seed != rec_d12.meta["seed"]:
        raise ValueError("Comparison requires a common seed")
    end_time = max(rec.meta["end_time"], rec_d12.meta["end_time"])
    fig = plt.figure(
        figsize=(20, 12),
        facecolor=BG
    )

    gs = fig.add_gridspec(
        2, 6,
        height_ratios=[3, 1.2],
        hspace=0.25,
        wspace=0.5
    )

    ax_base = fig.add_subplot(gs[0, :3])
    ax_d12 = fig.add_subplot(gs[0, 3:])

    ax_busy = fig.add_subplot(gs[1, :2])
    ax_regular = fig.add_subplot(gs[1, 2:4])
    ax_priority = fig.add_subplot(gs[1, 4:])

    fig.suptitle(
        "THEME PARK ATTRACTION SIMULATION",
        color=WHITE,
        fontsize=24,
        fontweight="bold",
        y=0.97
    )

    time_text = fig.text(
        0.5, 0.925, "",
        color=MUTED,
        fontsize=13,
        ha="center"
    )


    fig.subplots_adjust(
        top=0.90,
        bottom=0.07,
        left=0.05,
        right=0.97
    )


    dashboard_fig = fig
    cursors = [
        draw_chart_v2(
            ax_busy, "N_B", "Seat Occupancy (%)", 20, rec, params, rec_d12, params_d12, end_time
        ),
        draw_chart_v2(
            ax_regular, "Q_R", "Regular Queue | 10-min Avg.", 20, rec, params, rec_d12, params_d12, end_time
        ),
        draw_chart_v2(
            ax_priority, "Q_P", "Priority Queue | 10-min Avg.", 20, rec, params, rec_d12, params_d12, end_time
        )
    ]


    def update_dashboard(t):

        draw_scenario(
            ax_base, rec, params, t,
            "BASELINE", BLUE
        )

        draw_effects(ax_base, rec, params, t)

        draw_scenario(
            ax_d12, rec_d12, params_d12, t,
            "D1.2 | Demand +20%", "#A78BFA"
        )

        draw_effects(
            ax_d12, rec_d12, params_d12, t
        )

        for cursor in cursors:
            cursor.set_xdata([t, t])

        time_text.set_text(
            f"TIME: {t:.2f} min | CRN SEED: {seed}"
        )



    update_dashboard(0)
    return dashboard_fig, update_dashboard, (ax_base, ax_d12)


class NotebookAnimation(FuncAnimation):
    """Notebook HTML için kareleri sıkıştırılmış JPEG olarak gömer (genel ayarları değiştirmez).

    20 × 12 inç × 80 dpi = 1600 × 960 piksel kare; 61 kare yaklaşık 13 MB.
    Gömme sınırı (varsayılan 20 MB) kareler kesilmesin diye 40 MB yapılır.
    """

    def to_jshtml(self, fps=None, embed_frames=True, default_mode=None):
        with rc_context({"animation.frame_format": "jpeg", "savefig.dpi": 80,
                         "animation.embed_limit": 40}):
            return super().to_jshtml(fps=fps, embed_frames=embed_frames,
                                     default_mode=default_mode)


def create_animation(rec, params, rec_d12, params_d12, *, start=0, stop=30,
                     frames=61, interval=250):
    """to_jshtml() ile gösterilmeye hazır animasyon döndürür.

    Varsayılan aralık günün ilk 30 dakikasıdır; kapanış dönemi için start/stop
    değiştirilebilir. Grafikler bütün günü göstermeye devam eder.
    """
    end = max(rec.meta["end_time"], rec_d12.meta["end_time"])
    stop = min(stop, end)
    if not 0 <= start < stop or frames < 2 or interval <= 0:
        raise ValueError("Invalid animation range, frame count or interval")
    fig, update, _ = build_dashboard(rec, params, rec_d12, params_d12)
    anim = NotebookAnimation(fig, update, frames=np.linspace(start, stop, frames),
                         interval=interval, repeat=False, blit=False)
    plt.close(fig)
    return anim
