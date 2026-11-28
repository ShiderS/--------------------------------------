import numpy as np
import matplotlib.pyplot as plt

# 1. Исходные данные
N = 15
x_nodes = np.array([0, 1, 2, 3])
f_vals = np.array([
    1.0 + (N % 3) * 0.5,
    2.5 - (N % 4) * 0.3,
    0.5 + (N % 5) * 0.4,
    4.0 - (N % 2) * 1.0
])

# Этап 1: СЛАУ и интерполяция

A = np.array([
    [x_nodes[0] ** 3, x_nodes[0] ** 2, x_nodes[0], 1],
    [x_nodes[1] ** 3, x_nodes[1] ** 2, x_nodes[1], 1],
    [x_nodes[2] ** 3, x_nodes[2] ** 2, x_nodes[2], 1],
    [x_nodes[3] ** 3, x_nodes[3] ** 2, x_nodes[3], 1]
])
a3, a2, a1, a0 = np.linalg.solve(A, f_vals)

def P(x):
    return a3 * x ** 3 + a2 * x ** 2 + a1 * x + a0

# Этап 2: Численное интегрирование

a_int, b_int = 0, 3
I_exact = (a3 / 4) * (b_int ** 4) + (a2 / 3) * (b_int ** 3) + (a1 / 2) * (b_int ** 2) + a0 * b_int

def left_rect(func, a, b, n):
    h = (b - a) / n
    return np.sum(func(np.linspace(a, b - h, n))) * h

def mid_rect(func, a, b, n):
    h = (b - a) / n
    return np.sum(func(np.linspace(a + h / 2, b - h / 2, n))) * h

def trapezoidal(func, a, b, n):
    h = (b - a) / n
    x = np.linspace(a, b, n + 1)
    y = func(x)
    return h * (0.5 * y[0] + np.sum(y[1:-1]) + 0.5 * y[-1])

def simpson_1_3(func, a, b, n):
    h = (b - a) / n
    x = np.linspace(a, b, n + 1)
    y = func(x)
    return h/3 * (y[0] + 4 * np.sum(y[1:-1:2]) + 2 * np.sum(y[2:-2:2]) + y[-1])

def simpson_3_8(func, a, b, n):
    h = (b - a) / n
    x = np.linspace(a, b, n + 1)
    y = func(x)
    s = y[0] + y[-1]
    for i in range(1, n):
        s += 2 * y[i] if i % 3 == 0 else 3 * y[i]
    return (3 * h / 8) * s

methods = {
    "Левые прямоуг.": left_rect,
    "Средние прямоуг.": mid_rect,
    "Трапеции": trapezoidal,
    "Симпсона 1/3": simpson_1_3,
    "Симпсона 3/8": simpson_3_8
}

# Этап 3: Графики и сходимость

N_vals = np.array([6, 12, 24, 48, 96])
h_vals = (b_int - a_int) / N_vals

# График 1: Геометрия интеграла
fig, ax1 = plt.subplots(figsize=(8, 5))
x_plot = np.linspace(a_int, b_int, 200)
y_plot = P(x_plot)

ax1.scatter(x_nodes, f_vals, color='red', s=100, zorder=5, label='Узлы интерполяции')
ax1.plot(x_plot, y_plot, 'b-', linewidth=2, label='Полином P(x)')
ax1.fill_between(x_plot, y_plot, color='blue', alpha=0.2, label='Область интеграла')
ax1.set_xlabel('x'); ax1.set_ylabel('P(x)')
ax1.set_title('Геометрический смысл интеграла')
ax1.legend(); ax1.grid(True)
plt.tight_layout(); plt.show()

# График 2: Сходимость (log-log)
fig, ax2 = plt.subplots(figsize=(8, 5))
colors = ['green', 'purple', 'orange', 'cyan', 'magenta']

for i, (name, method) in enumerate(methods.items()):
    errors = []
    for n in N_vals:
        err = abs(I_exact - method(P, a_int, b_int, n))
        errors.append(err if err > 1e-15 else 1e-15) # Защита от log(0)
    
    errors = np.array(errors)
    ax2.loglog(h_vals, errors, 'o-', color=colors[i], label=name)
    
    # МНК для наклона (только для методов с ненулевой ошибкой)
    if np.all(errors > 1e-14):
        p, _ = np.polyfit(np.log(h_vals), np.log(errors), 1)
        print(f"Теоретический порядок сходимости ({name}): p ≈ {p:.2f}")

ax2.set_xlabel('log(h)'); ax2.set_ylabel('log(ε)')
ax2.set_title('График сходимости методов (log-log)')
ax2.legend(); ax2.grid(True, which="both", ls="--")
plt.tight_layout(); plt.show()