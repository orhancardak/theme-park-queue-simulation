"""B(t), Q(t) ve araç doluluğu N_B(t) grafikleri (tek replikasyon, sağdan sürekli basamak)."""
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator
from p16_contract import Records


def plot_replication(records: Records):
    """(figure, axes) döndürür; ham kayıtları değiştirmez, kapanış sonrası hizmeti de çizer.

    Paneller: B(t) aracın meşguliyeti, Q_R(t) regular kuyruk, Q_P(t) priority kuyruk,
    N_B(t) araçtaki kişi sayısı (koltuk doluluğu; kesikli çizgi = kapasite C).
    """
    # Aynı zamanda birden çok olay varsa bir sonraki aralığı son satır belirler.
    state = records.state_log.drop_duplicates(subset='t', keep='last')
    capacity = records.params.capacity
    fig, axes = plt.subplots(4, 1, sharex=True, figsize=(12, 10), layout='constrained')
    # Dört panel: her durum değişkeni sağdan sürekli basamak (where='post') olarak çizilir.
    for ax, column, label, color in zip(
        axes, ('S', 'Q_R', 'Q_P', 'N_B'),
        ('B(t) — araç meşgul', 'Q_R(t) — regular kuyruk', 'Q_P(t) — priority kuyruk',
         'N_B(t) — araçtaki kişi'),
        ('#28764C', '#2563EB', '#D97706', '#7C3AED'),
    ):
        ax.step(state['t'], state[column], where='post', color=color, linewidth=1.4)
        ax.axvline(records.close_time, color='#64748B', linestyle='--',
                   label=f'Park kapanışı ({records.close_time:g} dk)')
        ax.set_ylabel(label)
        ax.grid(axis='y', alpha=0.25)
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    axes[3].axhline(capacity, color='#7C3AED', linestyle=':', linewidth=1,
                    label=f'Kapasite C = {capacity}')
    for ax in axes[:3]:
        ax.legend(loc='upper right')
    axes[3].legend(loc='lower left')
    axes[0].set_yticks([0, 1])
    axes[0].set_ylim(-0.1, 1.1)
    for ax in axes[1:]:
        ax.set_ylim(bottom=0)
    axes[3].set_ylim(0, capacity + 2)
    axes[-1].set_xlim(0, records.end_time)
    axes[-1].set_xlabel('Simülasyon zamanı (dk)')
    fig.suptitle(f"Tek replikasyon — {records.meta.get('scenario', 'senaryo')} | seed = {records.meta.get('seed')}")
    return fig, axes
