import numpy as np
import random

#  Patrones 10x5 
#  1, 2 y 4 de la diapositiva
#  1 = celda negra y 0 = celda blanca

pattern1 = [
    [1, 1, 0, 0, 0],
    [1, 1, 0, 0, 0],
    [0, 1, 0, 0, 0],
    [0, 1, 0, 0, 0],
    [0, 1, 0, 0, 0],
    [0, 1, 0, 0, 0],
    [0, 1, 0, 0, 0],
    [0, 1, 0, 0, 0],
    [0, 1, 0, 0, 0],
    [0, 1, 0, 0, 0],
]

pattern2 = [
    [0, 1, 1, 0, 0],
    [0, 1, 1, 0, 0],
    [0, 1, 1, 0, 0],
    [0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0],
    [1, 1, 1, 0, 0],
    [0, 1, 0, 0, 0],
    [0, 1, 0, 0, 0],
    [0, 1, 1, 1, 0],
    [0, 1, 1, 1, 0],
]

pattern_4 = [
    [1, 1, 0, 1, 1],
    [1, 1, 0, 1, 1],
    [1, 1, 0, 1, 1],
    [1, 1, 0, 1, 1],
    [1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1],
    [0, 1, 0, 1, 1],
    [0, 1, 0, 1, 1],
    [0, 1, 0, 1, 1],
]

PATTERN_HEIGHT = 10
PATTERN_WIDTH = 5
N = PATTERN_HEIGHT * PATTERN_WIDTH  


def grid_to_vector_pm1(grid):
    # Convierte la matriz 10x5 de 0/1 a vector de tamaño n con valores -1/+1
    arr = np.array(grid, dtype=int).reshape(-1)
    arr = np.where(arr == 1, 1, -1)
    return arr


# Vectores para entrenamiento
patterns = [
    grid_to_vector_pm1(pattern_1),
    grid_to_vector_pm1(pattern_2),
    grid_to_vector_pm1(pattern_4),
]

# entrenamiento Hopfield

def train_hopfield(patterns):
    n = patterns[0].shape[0]
    W = np.zeros((n, n))

    for x in patterns:
        x = x.reshape(n, 1)
        W += x @ x.T

    # Sin auto-conexiones
    np.fill_diagonal(W, 0)
    return W / n  # normalización opcional

def sign(x):
    return 1 if x >= 0 else -1


def update_async(state, W, steps=1):
    n = len(state)
    s = state.copy()

    for _ in range(steps):
        indices = list(range(n))
        random.shuffle(indices)
        for i in indices:
            h_i = np.dot(W[i], s)
            s[i] = sign(h_i)
    return s
    

def vector_to_grid(state):
    """Convierte vector -1/+1 a matriz 10x5 de 0/1 para imprimir."""
    arr = np.where(state.reshape(PATTERN_HEIGHT, PATTERN_WIDTH) == 1, 1, 0)
    return arr


def print_grid(state, title=None):
    grid = vector_to_grid(state)
    if title:
        print(title)
    for row in grid:
        line = ''.join('#' if v == 1 else '.' for v in row)
        print(line)
    print()


def add_noise(state, noise_ratio=0.2):
    s = state.copy()
    n = len(s)
    k = int(n * noise_ratio)
    indices = random.sample(range(n), k)
    for i in indices:
        s[i] *= -1
    return s

#  ejemplo

def main():
    print("Número de neuronas N =", N)

    # Estimaciones de capacidad de Hopfield basadas en las dos fórmulas dadas
    p_est1 = 0.15 * N
    p_est2 = N / (2 * np.log2(N))
    print(f"Capacidad aproximada (p ≈ 0.15N):              p ≈ {p_est1:.2f}")
    print(f"Capacidad aproximada (p ≈ N / (2 log2 N)):     p ≈ {p_est2:.2f}\n")

    # entrenamiento de la red
    W = train_hopfield(patterns)

    # patrones originales
    print("Patrones de entrenamiento (1, 2 y 4):\n")
    print_grid(patterns[0], "Patrón 1")
    print_grid(patterns[1], "Patrón 2")
    print_grid(patterns[2], "Patrón 4")

    # tomamos el patron 2 y lo dañamos
    original = patterns[1]
    noisy = add_noise(original, noise_ratio=0.25)

    print("Entrada basada en el dígito 2:\n")
    print_grid(noisy, "Patrón 2 con ruido")

    # recovery
    recovered = update_async(noisy, W, steps=5)

    print("Patrón recuperado por la red de Hopfield:\n")
    print_grid(recovered, "Salida de la red")

    # checamos si coincide con algún patron almacenado
    for idx, p in enumerate(patterns):
        same = np.array_equal(recovered, p)
        print(f"Coincide con el patrón {idx + 1}? ->", "Si" if same else "No")


if __name__ == "__main__":
    main()
