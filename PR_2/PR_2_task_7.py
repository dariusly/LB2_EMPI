"""Практична робота №2, розділ 7. Статистична обробка агрегованих даних.
1) віконне згладжування; 2) експоненціальне згладжування;
3) вейвлет-скейлограма (MexH) і порівняння з іншими базовими вейвлетами."""
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import pywt


head = [1, 2, 0, 1, 2, 0, 0, 0, 0, 1, 3, 0, 11, 35, 40, 22, 43, 52, 35, 32]
tail = [38, 45, 23, 43, 23, 53, 10, 19, 55, 38, 37, 44, 16, 22, 5, 12, 32, 35, 40]
rng = np.random.default_rng(1)
n_mid = 600 - len(head) - len(tail)
trend = 33 + 8 * np.sin(np.linspace(0, 6 * np.pi, n_mid))          # повільна складова
mid = np.clip(rng.normal(trend, 14), 0, None).round()               # шум
D = np.array(head + list(mid) + tail, dtype=float)
N = len(D)


def window_smooth(d, w):
    """Просте ковзне середнє з вікном 2w+1 (на краях вікно звужується)."""
    out = np.empty(len(d))
    for k in range(len(d)):
        lo, hi = max(0, k - w), min(len(d), k + w + 1)
        out[k] = d[lo:hi].mean()
    return out


M = 8
Z = np.array([window_smooth(D, j) for j in range(M)])      # j = 0 -> вихідний ряд

fig, (ax0, ax1, ax2) = plt.subplots(3, 1, figsize=(10, 8))
ax0.plot(D); ax0.set_title('Вихідний ряд')
ax1.plot(Z[7]); ax1.set_title('Віконне згладжування, w = 7 (вікно 15 точок)')
ax2.pcolor(Z, cmap='plasma'); ax2.set_title('Рівні згладжування (вісь Y — півширина вікна)')
fig.tight_layout(); fig.savefig('fig1_window.png', dpi=110); plt.close(fig)

def exp_smooth(d, alf):
    s = np.empty(len(d)); s[0] = d[0]
    for k in range(1, len(d)):
        s[k] = alf * d[k] + (1 - alf) * s[k - 1]
    return s


M2 = 5
alphas = [j / M2 for j in range(M2)]
Z2 = np.array([exp_smooth(D, a) for a in alphas])

fig, (ax0, ax1, ax2) = plt.subplots(3, 1, figsize=(10, 8))
ax0.plot(D); ax0.set_title('Вихідний ряд')
ax1.plot(Z2[2]); ax1.set_title('Експоненціальне згладжування, α = 0,4')
ax2.pcolor(Z2, cmap='plasma'); ax2.set_title('Рівні згладжування (вісь Y — номер α: 0; 0,2; 0,4; 0,6; 0,8)')
fig.tight_layout(); fig.savefig('fig2_exp.png', dpi=110); plt.close(fig)

f_s = 100
t = np.arange(N)


def scaleogram(wavelet, ax, title):
    cwtmatr, freqs = pywt.cwt(D, np.arange(1, N), wavelet, sampling_period=1 / f_s)
    ax.pcolormesh(t, freqs, np.abs(cwtmatr), cmap='inferno', shading='auto')
    ax.set_ylim(0, 10 if wavelet == 'mexh' else freqs.max() / 6)
    ax.set_ylabel('Масштаб (частота)'); ax.set_title(title)
    return cwtmatr


fig, (ax1, ax4) = plt.subplots(2, 1, sharex=True, figsize=(10, 8))
ax1.plot(t, D); ax1.grid(True)
ax1.set_ylabel('Кількість публікацій'); ax1.set_title('Динаміка публікацій')
scaleogram('mexh', ax4, 'Скейлограма на базі вейвлета MexH')
ax4.set_xlabel('Час')
fig.tight_layout(); fig.savefig('fig3_mexh.png', dpi=110); plt.close(fig)


wavelets = [('mexh', 'Mexican Hat (MexH)'), ('gaus1', 'Gaus1 (1-ша похідна Гаусіана)'),
            ('morl', 'Morlet'), ('gaus4', 'Gaus4 (4-та похідна Гаусіана)')]
scales = np.arange(1, 65)
Dc = D - D.mean()
fig, axs = plt.subplots(len(wavelets), 1, sharex=True, figsize=(10, 11))
res = {}
for ax, (w, name) in zip(axs, wavelets):
    coef, _ = pywt.cwt(Dc, scales, w, sampling_period=1 / f_s)
    res[w] = np.abs(coef)
    ax.pcolormesh(t, scales, res[w], cmap='inferno', shading='auto',
                  vmax=np.percentile(res[w], 99))
    ax.set_ylabel('Масштаб'); ax.set_title('Скейлограма: ' + name)
axs[-1].set_xlabel('Час')
fig.tight_layout(); fig.savefig('fig4_compare.png', dpi=110); plt.close(fig)

from numpy.polynomial.hermite import hermval


def psi_shape(name, x):
    if name == 'mexh':                      # 2-га похідна Гаусіана
        return (1 - x ** 2) * np.exp(-x ** 2 / 2)
    if name == 'morl':                      # дійсна частина вейвлета Морле
        return np.exp(-x ** 2 / 2) * np.cos(5 * x)
    n = int(name[4:])                       # gausN: N-та похідна exp(-x^2)
    c = np.zeros(n + 1); c[n] = 1
    return (-1) ** n * hermval(x, c) * np.exp(-x ** 2)


xs = np.linspace(-8, 8, 1024)
fig, axs = plt.subplots(1, 4, figsize=(12, 2.6))
for ax, (w, name) in zip(axs, wavelets):
    ax.plot(xs, psi_shape(w, xs)); ax.set_title(w); ax.grid(True)
fig.tight_layout(); fig.savefig('fig5_wavelets.png', dpi=110); plt.close(fig)

print('N =', N, '| mean =', round(D.mean(), 2), '| std =', round(D.std(), 2))
for j in (1, 3, 5, 7):
    print(f'Window w={j}: std = {Z[j].std():.2f}')
for a_, z in zip(alphas, Z2):
    print(f'Exp alpha={a_:.1f}: std = {z.std():.2f}')
for w, _ in wavelets:
    prof = res[w].mean(axis=1)
    print(f'{w}: домінуючий масштаб = {scales[prof.argmax()]}, max|W| = {res[w].max():.1f}')