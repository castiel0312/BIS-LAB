"""Lab-4: Grey Wolf Optimizer (minimise f(x) = x^2)

D = |C . Xp - X| ,  X_new = Xp - A . D
A = 2 a r1 - a ,  C = 2 r2 ,  a decreases linearly from 2 to 0
X(t+1) = (X1 + X2 + X3) / 3     (alpha, beta, delta leaders)
"""
import random

# ---- Input ----
OBJECTIVE = lambda x: x * x
N_WOLVES = 10
DIM = 1
LOW, HIGH = -10.0, 10.0
ITERATIONS = 30
SEED = 4211

random.seed(SEED)


def f(pos):
    return sum(OBJECTIVE(v) for v in pos)


def gwo():
    # (A) initialise random wolf positions
    wolves = [[random.uniform(LOW, HIGH) for _ in range(DIM)] for _ in range(N_WOLVES)]
    history = []
    for t in range(ITERATIONS):
        # (B) fitness  (C) identify alpha, beta, delta
        wolves.sort(key=f)
        alpha, beta, delta = wolves[0][:], wolves[1][:], wolves[2][:]
        history.append(f(alpha))
        a = 2 - 2 * t / ITERATIONS                                  # (F) decrease a from 2 to 0
        new_wolves = []
        for w in wolves:
            new_pos = []
            for d in range(DIM):
                cand = []
                for leader in (alpha, beta, delta):                 # (D) distance from each leader
                    A = 2 * a * random.random() - a
                    C = 2 * random.random()
                    D = abs(C * leader[d] - w[d])
                    cand.append(leader[d] - A * D)
                x = sum(cand) / 3                                   # (E) average of 3 candidates
                new_pos.append(max(LOW, min(HIGH, x)))
            new_wolves.append(new_pos)
        wolves = new_wolves                                         # (G) recalculated next loop
    wolves.sort(key=f)
    return wolves[0], f(wolves[0]), history


if __name__ == "__main__":
    best, best_fit, hist = gwo()
    print("Output:")
    for i in range(3):
        print(f"I{i + 1}: {hist[i]:.7f}")
    print("Best Soln:", "[" + ", ".join(f"{v:.0f}" for v in best) + "]")
    print(f"Object value: {best_fit:.6f}")
