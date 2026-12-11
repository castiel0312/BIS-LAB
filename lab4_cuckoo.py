"""Lab-4: Cuckoo Search  (minimise f(x) = x^2)

x_i^(t+1) = x_i^t + alpha (.) Levy(beta)          (Levy flight)
nest replacement : keep x_new if f(x_new) < f(x_j) for a randomly chosen nest j
nest discovery   : a fraction pa of the worst nests is abandoned and rebuilt
"""
import math
import random

# ---- Input ----
OBJECTIVE = lambda x: x * x
N_NESTS = 5
DIM = 1
LOW, HIGH = -5.0, 5.0
ITERATIONS = 100
ALPHA = 0.1       # step-size parameter
BETA = 1.5        # Levy exponent
PA = 0.25         # discovery probability
SEED = 1

random.seed(SEED)


def levy_step(beta=BETA):
    """Mantegna's algorithm for a Levy-distributed step."""
    sigma = (math.gamma(1 + beta) * math.sin(math.pi * beta / 2) /
             (math.gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2))) ** (1 / beta)
    u = random.gauss(0, sigma)
    v = random.gauss(0, 1)
    return u / abs(v) ** (1 / beta)


def clip(x):
    return max(LOW, min(HIGH, x))


def f(nest):
    return sum(OBJECTIVE(v) for v in nest)


def cuckoo_search():
    # initialise random nests (candidate solutions) and evaluate
    nests = [[random.uniform(LOW, HIGH) for _ in range(DIM)] for _ in range(N_NESTS)]
    fits = [f(n) for n in nests]
    history = []
    for it in range(1, ITERATIONS + 1):
        for i in range(N_NESTS):
            # explore: generate a new solution by Levy flight
            new = [clip(v + ALPHA * levy_step()) for v in nests[i]]
            new_fit = f(new)
            # compare with a randomly selected nest
            j = random.randrange(N_NESTS)
            if new_fit < fits[j]:
                nests[j], fits[j] = new, new_fit
        # discover and abandon a fraction pa of the worst nests
        order = sorted(range(N_NESTS), key=lambda k: fits[k], reverse=True)
        for k in order[:max(1, int(PA * N_NESTS))]:
            nests[k] = [random.uniform(LOW, HIGH) for _ in range(DIM)]
            fits[k] = f(nests[k])
        history.append(min(fits))                                   # best so far this iteration
    b = min(range(N_NESTS), key=lambda k: fits[k])
    return nests[b], fits[b], history


if __name__ == "__main__":
    best, best_fit, hist = cuckoo_search()
    print("Output")
    for it in (1, 10, 50, ITERATIONS):
        print(f"It {it}: {hist[it - 1]:.2g}")
    print("best soln", "[" + ", ".join(f"{v:.3f}" for v in best) + "]")
    print(f"Objective Value: {best_fit:.3g}")
