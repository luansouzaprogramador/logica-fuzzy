import numpy as np
import matplotlib.pyplot as plt
import skfuzzy as fuzz
from skfuzzy import control as ctrl
from mpl_toolkits.mplot3d import Axes3D

# -------------------------
# Parte 1: Funções de pertinência (gráficos)


def triangular(x, a, b, c):
    return np.maximum(np.minimum((x-a)/(b-a), (c-x)/(c-b)), 0)


# 1. QueueSec (0–30 veículos)
x_queue = np.linspace(0, 30, 300)
queue_baixa = fuzz.trimf(x_queue, [0, 0, 12])
queue_media = fuzz.trimf(x_queue, [8, 15, 22])
queue_alta = fuzz.trimf(x_queue, [18, 30, 30])

plt.figure(figsize=(6, 4))
plt.plot(x_queue, queue_baixa, label="Baixa")
plt.plot(x_queue, queue_media, label="Média")
plt.plot(x_queue, queue_alta, label="Alta")
plt.title("Funções de pertinência - QueueSec")
plt.xlabel("Número de veículos")
plt.ylabel("Pertinência")
plt.legend()
plt.grid(True)
plt.show()

# 2. WaitTimeSec (0–120 s)
x_wait = np.linspace(0, 120, 300)
wait_curto = fuzz.trimf(x_wait, [0, 0, 45])
wait_medio = fuzz.trimf(x_wait, [30, 60, 90])
wait_longo = fuzz.trimf(x_wait, [75, 120, 120])

plt.figure(figsize=(6, 4))
plt.plot(x_wait, wait_curto, label="Curto")
plt.plot(x_wait, wait_medio, label="Médio")
plt.plot(x_wait, wait_longo, label="Longo")
plt.title("Funções de pertinência - WaitTimeSec")
plt.xlabel("Tempo de espera (s)")
plt.ylabel("Pertinência")
plt.legend()
plt.grid(True)
plt.show()

# 3. GreenAdj (–10 a +30 s)
x_green = np.linspace(-10, 30, 300)
green_reduzir = fuzz.trimf(x_green, [-10, -10, 5])
green_manter = fuzz.trimf(x_green, [-2, 0, 10])
green_aumentar = fuzz.trimf(x_green, [5, 30, 30])

plt.figure(figsize=(6, 4))
plt.plot(x_green, green_reduzir, label="Reduzir")
plt.plot(x_green, green_manter, label="Manter")
plt.plot(x_green, green_aumentar, label="Aumentar")
plt.title("Funções de pertinência - GreenAdj")
plt.xlabel("Ajuste no tempo de verde (s)")
plt.ylabel("Pertinência")
plt.legend()
plt.grid(True)
plt.show()

# -------------------------
# Parte 2: Regras fuzzy com scikit-fuzzy

QueueSec = ctrl.Antecedent(np.arange(0, 31, 1), 'QueueSec')
WaitTimeSec = ctrl.Antecedent(np.arange(0, 121, 1), 'WaitTimeSec')
GreenAdj = ctrl.Consequent(np.arange(-10, 31, 1), 'GreenAdj')

QueueSec['Baixa'] = fuzz.trimf(QueueSec.universe, [0, 0, 12])
QueueSec['Média'] = fuzz.trimf(QueueSec.universe, [8, 15, 22])
QueueSec['Alta'] = fuzz.trimf(QueueSec.universe, [18, 30, 30])

WaitTimeSec['Curto'] = fuzz.trimf(WaitTimeSec.universe, [0, 0, 45])
WaitTimeSec['Médio'] = fuzz.trimf(WaitTimeSec.universe, [30, 60, 90])
WaitTimeSec['Longo'] = fuzz.trimf(WaitTimeSec.universe, [75, 120, 120])

GreenAdj['Reduzir'] = fuzz.trimf(GreenAdj.universe, [-10, -10, 0])
GreenAdj['Manter'] = fuzz.trimf(GreenAdj.universe, [-5, 0, 12])
GreenAdj['Aumentar'] = fuzz.trimf(GreenAdj.universe, [8, 30, 30])

# Regras fuzzy (8)
rule1 = ctrl.Rule(QueueSec['Baixa'] &
                  WaitTimeSec['Curto'], GreenAdj['Reduzir'])
rule2 = ctrl.Rule(QueueSec['Baixa'] & WaitTimeSec['Médio'], GreenAdj['Manter'])
rule3 = ctrl.Rule(QueueSec['Média'] & WaitTimeSec['Médio'], GreenAdj['Manter'])
rule4 = ctrl.Rule(QueueSec['Alta'] & WaitTimeSec['Curto'], GreenAdj['Manter'])
rule5 = ctrl.Rule(QueueSec['Alta'] &
                  WaitTimeSec['Médio'], GreenAdj['Aumentar'])
rule6 = ctrl.Rule(QueueSec['Alta'] &
                  WaitTimeSec['Longo'], GreenAdj['Aumentar'])
rule7 = ctrl.Rule(QueueSec['Baixa'] & WaitTimeSec['Longo'], GreenAdj['Manter'])
rule8 = ctrl.Rule(QueueSec['Média'] & WaitTimeSec['Curto'], GreenAdj['Manter'])

green_ctrl = ctrl.ControlSystem(
    [rule1, rule2, rule3, rule4, rule5, rule6, rule7, rule8])
green_sim = ctrl.ControlSystemSimulation(green_ctrl)

# Exemplo de simulação
green_sim.input['QueueSec'] = 12
green_sim.input['WaitTimeSec'] = 70
green_sim.compute()
print("Ajuste no tempo de verde:", green_sim.output['GreenAdj'])

GreenAdj.view(sim=green_sim)
plt.show()

# -------------------------
# Parte 3: Superfície 3D
x_range = np.arange(0, 31, 1)
y_range = np.arange(0, 121, 2)
X, Y = np.meshgrid(x_range, y_range)
Z = np.zeros_like(X, dtype=float)

for i in range(X.shape[0]):
    for j in range(X.shape[1]):
        sim = ctrl.ControlSystemSimulation(green_ctrl)
        sim.input['QueueSec'] = X[i, j]
        sim.input['WaitTimeSec'] = Y[i, j]
        try:
            sim.compute()
            Z[i, j] = sim.output['GreenAdj']
        except KeyError:
            Z[i, j] = 0  # valor padrão para evitar buracos

fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111, projection='3d')
surf = ax.plot_surface(X, Y, Z, cmap='viridis')

ax.set_xlabel('QueueSec (número de veículos)')
ax.set_ylabel('WaitTimeSec (tempo de espera em s)')
ax.set_zlabel('GreenAdj (ajuste no verde em s)')
ax.set_title('Superfície fuzzy: entradas vs saída')

fig.colorbar(surf, shrink=0.5, aspect=5)
plt.show()
