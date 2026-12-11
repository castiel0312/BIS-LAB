"""Lab-3: Ant Colony Optimization for the Travelling Salesman Problem (shortest tour)

p_ij^k = [tau_ij]^alpha [eta_ij]^beta / sum_l [tau_il]^alpha [eta_il]^beta ,  eta_ij = 1/d_ij
tau_ij <- (1 - rho) * tau_ij + delta_tau_ij
"""
import math
import random

# ---- Input ----
CITIES = [(0, 0), (2, 6), (5, 3), (6, 7), (8, 2), (1, 4)]
N_ANTS = 10
ITERATIONS = 100
ALPHA = 1.0       # importance of pheromone
BETA = 3.0        # importance of heuristic information
RHO = 0.5         # evaporation rate
Q = 100.0         # pheromone deposit constant
SEED = 1

random.seed(SEED)
N = len(CITIES)
DIST = [[math.dist(a, b) for b in CITIES] for a in CITIES]


def tour_length(tour):
    return sum(DIST[tour[i]][tour[(i + 1) % N]] for i in range(N))


def construct_tour(tau):
    """Each ant chooses its next node probabilistically from pheromone and distance."""
    start = random.randrange(N)
    tour, unvisited = [start], set(range(N)) - {start}
    while unvisited:
        i = tour[-1]
        cand = list(unvisited)                                   # N_i^k : nodes still allowed
        weights = [(tau[i][j] ** ALPHA) * ((1.0 / DIST[i][j]) ** BETA) for j in cand]
        nxt = random.choices(cand, weights=weights)[0]
        tour.append(nxt)
        unvisited.remove(nxt)
    return tour


def aco():
    tau = [[1.0] * N for _ in range(N)]                           # initialise pheromone
    best_tour, best_len = None, float("inf")
    for _ in range(ITERATIONS):
        tours = [construct_tour(tau) for _ in range(N_ANTS)]      # construct solutions
        lengths = [tour_length(t) for t in tours]                 # evaluate solutions
        for i in range(N):                                        # evaporate
            for j in range(N):
                tau[i][j] *= (1 - RHO)
        for t, L in zip(tours, lengths):                          # reinforce good paths
            for k in range(N):
                a, b = t[k], t[(k + 1) % N]
                tau[a][b] += Q / L
                tau[b][a] += Q / L
            if L < best_len:
                best_tour, best_len = t[:], L
    return best_tour, best_len


def as_cycle_from(tour, start, second):
    """Rotate/orient the closed tour so it begins at `start` and then goes to `second`."""
    k = tour.index(start)
    t = tour[k:] + tour[:k]
    if t[1] != second:
        t = [t[0]] + t[1:][::-1]
    return t + [t[0]]


if __name__ == "__main__":
    print("Code Output: (Shortest path)")
    print("Input: cities =", CITIES)
    best_tour, best_len = aco()
    t = as_cycle_from(best_tour, start=5, second=1)
    print("Output: Tour Best:", "->".join(map(str, t)))
    print(f"Tour length = {best_len:.3f}")
