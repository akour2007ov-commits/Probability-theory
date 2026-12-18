from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
import torch

data_file = Path("lab_tensor_data.csv")

if data_file.exists():
    raw_np = np.loadtxt(data_file, delimiter=",", skiprows=1)
    data_tensor = torch.tensor(raw_np, dtype=torch.float64)
    print(f"Данные загружены из {data_file}, форма тензора: {tuple(data_tensor.shape)}")
else:
    torch.manual_seed(42)
    n_samples = 100

    # Нормальное распределение X ~ N(50, 12^2), целые числа от 0 до 100 включительно
    X_gen = torch.clamp(
        torch.round(torch.normal(mean=50.0, std=12.0, size=(n_samples,))),
        min=0,
        max=100,
    )

    # Нормальное распределение Y с отрицательной линейной корреляцией, в [0, 100]
    Y_gen = torch.clamp(
        torch.round(-0.8 * X_gen + 90.0 + torch.normal(mean=0.0, std=8.0, size=(n_samples,))),
        min=0,
        max=100,
    )

    data_tensor = torch.stack([X_gen, Y_gen], dim=1)  # Тензор формы (100, 2)

    np.savetxt(
        data_file,
        data_tensor.to(torch.int64).numpy(),
        delimiter=",",
        header="X,Y",
        comments="",
        fmt="%d",
    )
    print(f"Новый нормальный тензор [0, 100] создан 1 раз и сохранён в {data_file}")

X = data_tensor[:, 0]
Y = data_tensor[:, 1]
n = X.shape[0]
alpha = 0.05
gamma = 1.0 - alpha

def analyze_1d_tensor(t: torch.Tensor, name: str = "X", k: int = 10):
    print("\n" + "=" * 72)
    print(f"ЧАСТЬ 1: АНАЛИЗ ПРИЗНАКА {name} НА TENSOR (n = {n})")
    print("=" * 72)

    t_min = torch.min(t)
    t_max = torch.max(t)
    h = (t_max - t_min) / (k - 1)
    x0 = t_min - h / 2.0

    bins = x0 + torch.arange(k + 1, dtype=torch.float64) * h
    bins_adj = bins.clone()
    bins_adj[-1] += 1e-9

    in_bin = (t.unsqueeze(1) > bins_adj[:-1].unsqueeze(0)) & (
        t.unsqueeze(1) <= bins_adj[1:].unsqueeze(0)
    )
    counts = in_bin.sum(dim=0).to(torch.float64)
    mids = (bins[:-1] + bins[1:]) / 2.0
    rel_freqs = counts / n
    cum_freqs = torch.cumsum(rel_freqs, dim=0)

    df_series = pd.DataFrame({
        "Интервал": [f"({bins[i].item():.2f}; {bins[i+1].item():.2f}]" for i in range(k)],
        "Середина x_i": mids.numpy().round(3),
        "Частота m_i": counts.to(torch.int64).numpy(),
        "Отн. частота p*_i": rel_freqs.numpy().round(4),
        "Накопл. F*(x_i)": cum_freqs.numpy().round(4),
    })
    print("\n1. Интервальный вариационный ряд:")
    print(df_series.to_string(index=False))

    # Выборочные характеристики через операции с тензорами
    x_mean = torch.sum(mids * rel_freqs)
    d_v = torch.sum((mids**2) * rel_freqs) - x_mean**2
    sigma_v = torch.sqrt(d_v)
    s2 = (n / (n - 1)) * d_v
    s = torch.sqrt(s2)
    v_coef = (sigma_v / x_mean) * 100.0

    idx_mo = int(torch.argmax(counts).item())
    p_mo = rel_freqs[idx_mo]
    p_prev = rel_freqs[idx_mo - 1] if idx_mo > 0 else torch.tensor(0.0, dtype=torch.float64)
    p_next = rel_freqs[idx_mo + 1] if idx_mo < k - 1 else torch.tensor(0.0, dtype=torch.float64)
    mo = bins[idx_mo] + h * ((p_mo - p_prev) / ((p_mo - p_prev) + (p_mo - p_next)))

    idx_me = int(torch.nonzero(cum_freqs >= 0.5, as_tuple=True)[0][0].item())
    f_prev = cum_freqs[idx_me - 1] if idx_me > 0 else torch.tensor(0.0, dtype=torch.float64)
    me = bins[idx_me] + h * ((0.5 - f_prev) / rel_freqs[idx_me])

    centered = mids - x_mean
    mu3 = torch.sum((centered**3) * rel_freqs)
    mu4 = torch.sum((centered**4) * rel_freqs)

    print("\n2. Числовые характеристики:")
    print(f"   x_в = {x_mean.item():.4f}, D_в = {d_v.item():.4f}, sigma_в = {sigma_v.item():.4f}")
    print(f"   s^2 = {s2.item():.4f}, s = {s.item():.4f}")
    print(f"   Mo* = {mo.item():.4f}, Me* = {me.item():.4f}")

    # Критерий согласия Пирсона (объединение интервалов с m_i < 5)
    merged_bins = [bins[0].item()]
    merged_counts = []
    acc = 0.0
    counts_list = counts.tolist()
    for i in range(k):
        acc += counts_list[i]
        rem = sum(counts_list[i + 1 :])
        if acc >= 5 and (rem >= 5 or rem == 0):
            merged_bins.append(bins[i + 1].item())
            merged_counts.append(acc)
            acc = 0.0

    m_obs = torch.tensor(merged_counts, dtype=torch.float64)
    m_k = m_obs.shape[0]

    def norm_cdf(val_t: torch.Tensor, loc: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        z = (val_t - loc) / (scale * torch.sqrt(torch.tensor(2.0, dtype=torch.float64)))
        return 0.5 * (1.0 + torch.erf(z))

    left_edges = torch.tensor([-float("inf")] + merged_bins[1:-1], dtype=torch.float64)
    right_edges = torch.tensor(merged_bins[1:-1] + [float("inf")], dtype=torch.float64)

    p_theor = norm_cdf(right_edges, x_mean, s) - norm_cdf(left_edges, x_mean, s)
    m_theor = n * p_theor
    chi2_obs = torch.sum(((m_obs - m_theor) ** 2) / m_theor).item()
    df_chi2 = m_k - 3
    chi2_crit = stats.chi2.ppf(1 - alpha, df=df_chi2)

    print(f"\n3. Критерий Пирсона (r = {df_chi2}):")
    print(f"   chi2_набл = {chi2_obs:.4f}, chi2_кр = {chi2_crit:.4f}")
    if chi2_obs < chi2_crit:
        print("   Вывод: гипотеза H0 о нормальном распределении ПРИНИМАЕТСЯ.")
    else:
        print(f"   Вывод: гипотеза H0 о нормальном распределении ОТВЕРГАЕТСЯ; ")

    # Доверительные интервалы
    t_gamma = stats.t.ppf(1 - alpha / 2, df=n - 1)
    eps_a = t_gamma * s.item() / np.sqrt(n)
    chi2_low = stats.chi2.ppf((1 + gamma) / 2, df=n - 1)
    chi2_high = stats.chi2.ppf((1 - gamma) / 2, df=n - 1)
    ci_sigma = (s.item() * np.sqrt((n - 1) / chi2_low), s.item() * np.sqrt((n - 1) / chi2_high))

    print(f"\n4. Доверительные интервалы (gamma = {gamma}):")
    print(f"   Для мат. ожидания a: ({x_mean.item() - eps_a:.4f}; {x_mean.item() + eps_a:.4f})")
    print(f"   Для СКО sigma: ({ci_sigma[0]:.4f}; {ci_sigma[1]:.4f})")

    # Графики
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    x_grid = torch.linspace(bins[0] - h, bins[-1] + h, 300, dtype=torch.float64)
    pdf_grid = torch.exp(-0.5 * ((x_grid - x_mean) / s) ** 2) / (
        s * torch.sqrt(torch.tensor(2.0 * torch.pi, dtype=torch.float64))
    )
    cdf_grid = norm_cdf(x_grid, x_mean, s)

    axes[0].plot(mids.numpy(), rel_freqs.numpy(), "ro-", label="Полигон p*_i")
    axes[0].set_title(f"Полигон частот ({name})")
    axes[0].grid(True, linestyle="--", alpha=0.5)
    axes[0].legend()

    axes[1].bar(
        bins[:-1].numpy(), (rel_freqs / h).numpy(), width=h.item(),
        align="edge", color="lightgray", edgecolor="black", label="Гистограмма"
    )
    axes[1].plot(x_grid.numpy(), pdf_grid.numpy(), "r-", lw=2, label="f(x) норм.")
    axes[1].set_title(f"Гистограмма и f(x) ({name})")
    axes[1].grid(True, linestyle="--", alpha=0.5)
    axes[1].legend()

    f_emp_x = np.concatenate([[bins[0].item() - h.item()], bins.numpy(), [bins[-1].item() + h.item()]])
    f_emp_y = np.concatenate([[0.0, 0.0], cum_freqs.numpy(), [1.0]])
    axes[2].plot(f_emp_x, f_emp_y, "ro-", label="F*(x)")
    axes[2].plot(x_grid.numpy(), cdf_grid.numpy(), "b--", lw=2, label="F(x) норм.")
    axes[2].set_title(f"F*(x) и F(x) ({name})")
    axes[2].grid(True, linestyle="--", alpha=0.5)
    axes[2].legend()

    plt.tight_layout()
    plt.savefig(f"tensor_uniform_part1_{name}.png", dpi=150)
    plt.show()


analyze_1d_tensor(X, name="X", k=10)
analyze_1d_tensor(Y, name="Y", k=10)


print("\n" + "=" * 72)
print("ЧАСТЬ 2: КОРРЕЛЯЦИОННЫЙ И РЕГРЕССИОННЫЙ АНАЛИЗ НА TENSOR")
print("=" * 72)

kx, ky = 10, 10
hx = (torch.max(X) - torch.min(X)) / (kx - 1)
hy = (torch.max(Y) - torch.min(Y)) / (ky - 1)
bx = (torch.min(X) - hx / 2.0) + torch.arange(kx + 1, dtype=torch.float64) * hx
by = (torch.min(Y) - hy / 2.0) + torch.arange(ky + 1, dtype=torch.float64) * hy
bx[-1] += 1e-9
by[-1] += 1e-9

# Двумерная корреляционная матрица (kx, ky) через тензорные маски
in_x = (X.unsqueeze(1) > bx[:-1].unsqueeze(0)) & (X.unsqueeze(1) <= bx[1:].unsqueeze(0))
in_y = (Y.unsqueeze(1) > by[:-1].unsqueeze(0)) & (Y.unsqueeze(1) <= by[1:].unsqueeze(0))
corr_mat = torch.einsum("ni,nj->ij", in_x.to(torch.float64), in_y.to(torch.float64))

mx_mids = (bx[:-1] + bx[1:]) / 2.0
my_mids = (by[:-1] + by[1:]) / 2.0
mx = corr_mat.sum(dim=1)
my = corr_mat.sum(dim=0)

df_corr = pd.DataFrame(
    corr_mat.to(torch.int64).numpy(),
    index=np.round(mx_mids.numpy(), 2),
    columns=np.round(my_mids.numpy(), 2),
)
df_corr.index.name = "X \\ Y"
df_corr["m_x"] = mx.to(torch.int64).numpy()
df_corr.loc["m_y"] = np.append(my.to(torch.int64).numpy(), n)
print("\n1. Корреляционная таблица (тензор 10x10):")
print(df_corr)

# Центр распределения и СКО
x_bar = torch.sum(mx_mids * mx) / n
y_bar = torch.sum(my_mids * my) / n
sigma_x = torch.sqrt(torch.sum((mx_mids**2) * mx) / n - x_bar**2)
sigma_y = torch.sqrt(torch.sum((my_mids**2) * my) / n - y_bar**2)

print(f"\n2. Центр распределения: M_0({x_bar.item():.3f}; {y_bar.item():.3f})")
print(f"   sigma_x = {sigma_x.item():.3f}, sigma_y = {sigma_y.item():.3f}")

#Условные средние (опытные линии регрессии) через матричное умножение
y_cond_x = torch.where(mx > 0, (corr_mat @ my_mids) / mx, torch.tensor(float("nan"), dtype=torch.float64))
x_cond_y = torch.where(my > 0, (corr_mat.T @ mx_mids) / my, torch.tensor(float("nan"), dtype=torch.float64))

#Коэффициент корреляции и прямые регрессии
xy_mean = torch.sum(torch.outer(mx_mids, my_mids) * corr_mat) / n
r_v = (xy_mean - x_bar * y_bar) / (sigma_x * sigma_y)
rho_yx = r_v * (sigma_y / sigma_x)
b_yx = y_bar - rho_yx * x_bar
rho_xy = r_v * (sigma_x / sigma_y)
b_xy = x_bar - rho_xy * y_bar
t_obs = (r_v.item() * np.sqrt(n - 2)) / np.sqrt(1 - r_v.item() ** 2)
t_crit = stats.t.ppf(1 - alpha / 2, df=n - 2)
print(f"\n3. Коэффициент корреляции: r_в = {r_v.item():.4f} (T_набл = {t_obs:.2f}, t_кр = {t_crit:.2f})")
print(f"4. Уравнение регрессии Y на X: y_x = {rho_yx.item():.4f} * x + ({b_yx.item():.4f})")
print(f"   Уравнение регрессии X на Y: x_y = {rho_xy.item():.4f} * y + ({b_xy.item():.4f})")

#График регрессии
plt.figure(figsize=(8, 5.5))
plt.scatter(X.numpy(), Y.numpy(), alpha=0.45, color="gray", label="Поле корреляции")
plt.plot(mx_mids.numpy(), y_cond_x.numpy(), "bo--", label="Опытная y_x")
plt.plot(x_cond_y.numpy(), my_mids.numpy(), "gs--", label="Опытная x_y")
x_line = torch.linspace(torch.min(X), torch.max(X), 100, dtype=torch.float64)
y_line = torch.linspace(torch.min(Y), torch.max(Y), 100, dtype=torch.float64)
plt.plot(x_line.numpy(), (rho_yx * x_line + b_yx).numpy(), "r-", lw=2, label="Теор. Y на X")
plt.plot((rho_xy * y_line + b_xy).numpy(), y_line.numpy(), "m-", lw=2, label="Теор. X на Y")
plt.scatter([x_bar.item()], [y_bar.item()], color="black", s=70, zorder=5, label="Центр M_0")
plt.title("Корреляционное поле и линии регрессии (PyTorch Tensor)")
plt.xlabel("X")
plt.ylabel("Y")
plt.grid(True, linestyle="--", alpha=0.5)
plt.legend()
plt.tight_layout()
plt.savefig("tensor_part2_regression.png", dpi=150)
plt.show()