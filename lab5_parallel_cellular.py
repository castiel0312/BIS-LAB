"""Lab-5: Parallel Cellular Algorithm
Objective: f(x) = sum_i x_i^2   (minimise)

Each cell of a grid holds a candidate solution.  All cells are updated at the same time:
    x_new = x + r * (x_best_neighbour - x) + Normal(0, sigma)
    sigma = s * (U - L) * (1 - t/T)         (noise decay)
A cell accepts the new solution only if its fitness improves.
"""
import numpy as np
import matplotlib.pyplot as plt

# ---- Input / parameters ----
ROWS, COLS = 5, 5            # grid size (rows x columns)
DIM = 5                      # number of dimensions
LOW, HIGH = -5.0, 5.0        # lower / upper bounds
ITERATIONS = 30
NOISE_SCALE = 0.1            # s
SEED = 1

rng = np.random.default_rng(SEED)


def objective(X):
    """X has shape (..., DIM) -> sum of squares."""
    return np.sum(X ** 2, axis=-1)


def best_neighbour(fit):
    """For every cell, index (r, c) of the best cell among its 8 surrounding neighbours (torus grid)."""
    nb_r = np.zeros((ROWS, COLS), dtype=int)
    nb_c = np.zeros((ROWS, COLS), dtype=int)
    for i in range(ROWS):
        for j in range(COLS):
            best, pos = np.inf, (i, j)
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    if di == 0 and dj == 0:
                        continue
                    r, c = (i + di) % ROWS, (j + dj) % COLS
                    if fit[r, c] < best:
                        best, pos = fit[r, c], (r, c)
            nb_r[i, j], nb_c[i, j] = pos
    return nb_r, nb_c


def parallel_cellular():
    pop = rng.uniform(LOW, HIGH, size=(ROWS, COLS, DIM))        # initialise grid
    fit = objective(pop)                                        # fitness of each cell
    gbest = fit.min()                                           # global best
    history = []
    for t in range(1, ITERATIONS + 1):
        nb_r, nb_c = best_neighbour(fit)                        # 6.1 look at neighbours
        sigma = NOISE_SCALE * (HIGH - LOW) * (1 - t / ITERATIONS)
        r = rng.random((ROWS, COLS, 1))
        cand = pop + r * (pop[nb_r, nb_c] - pop) + rng.normal(0, sigma, size=pop.shape)   # 6.2
        cand = np.clip(cand, LOW, HIGH)                         # 6.3 keep within bounds
        cand_fit = objective(cand)
        better = cand_fit < fit                                 # 6.4 synchronous update, accept if better
        pop[better] = cand[better]
        fit[better] = cand_fit[better]
        gbest = min(gbest, fit.min())
        history.append(gbest)
        print(f"Iteration {t}/{ITERATIONS}, best: {gbest:.4g}")
    return gbest, history


if __name__ == "__main__":
    print("code output:")
    gbest, hist = parallel_cellular()
    plt.plot(range(1, ITERATIONS + 1), hist)
    plt.xlabel("Iteration")
    plt.ylabel("Best fitness")
    plt.title("Parallel Cellular Algorithm - convergence")
    plt.savefig("pca_convergence.png", dpi=120)
    plt.show()
