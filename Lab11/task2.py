import numpy as np
import DE_alg_RRC
import matplotlib.pyplot as plt

DT = 1E-3
T_TO_CHRG = 0.1
NO_OF_SAMPLES = int(T_TO_CHRG / DT)

R1 = 22E3
R2 = 5.39E3

t = np.linspace(0, T_TO_CHRG, NO_OF_SAMPLES)

for C in [0.47E-6, 1E-6, 2.2E-6]:
    Vc = DE_alg_RRC.fmodel(t, [R1, R2, C])
    plt.plot(t, Vc, label=f"C = {C*1E6:.2f} uF")

plt.xlabel("Time (s)")
plt.ylabel("Voltage (V)")
plt.title("Effect of C on charging curve")
plt.legend()
plt.grid(True)
plt.show()