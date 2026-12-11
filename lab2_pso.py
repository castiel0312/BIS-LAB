"""Lab-2 (B)/(C): Particle Swarm Optimization on f(x) = x^2 (minimise)
Version 1 : original PSO (1995)  - no inertia weight
Version 2 : modified PSO (1998)  - with inertia weight w = 0.7
"""
import random

# ---- Input ----
FUNCTION = lambda x: x * x
N_PARTICLES = 10
ITERATIONS = 50
C1 = 1.5          # cognitive coefficient
C2 = 1.5          # social coefficient
W = 0.7           # inertia weight (modified PSO only)
LOW, HIGH = -10, 10
SEED_1 = 1244
SEED_2 = 3


def pso(use_inertia, seed):
    random.seed(seed)
    vmax = 0.2 * (HIGH - LOW)
    # Step 1: initialise positions & velocities
    x = [random.uniform(LOW, HIGH) for _ in range(N_PARTICLES)]
    v = [random.uniform(-vmax, vmax) for _ in range(N_PARTICLES)]
    # Step 2 + 3: fitness and personal best
    pbest = x[:]
    pbest_fit = [FUNCTION(p) for p in x]
    # Step 4: global best
    g = min(range(N_PARTICLES), key=lambda i: pbest_fit[i])
    gbest, gbest_fit = pbest[g], pbest_fit[g]

    for _ in range(ITERATIONS):
        for i in range(N_PARTICLES):
            r1, r2 = random.random(), random.random()
            inertia = W * v[i] if use_inertia else v[i]            # Step 5: velocity update
            v[i] = inertia + C1 * r1 * (pbest[i] - x[i]) + C2 * r2 * (gbest - x[i])
            v[i] = max(-vmax, min(vmax, v[i]))
            x[i] = x[i] + v[i]                                      # position update
            x[i] = max(LOW, min(HIGH, x[i]))
            fit = FUNCTION(x[i])
            if fit < pbest_fit[i]:                                  # Step 6: update pbest, gbest
                pbest[i], pbest_fit[i] = x[i], fit
                if fit < gbest_fit:
                    gbest, gbest_fit = x[i], fit
    return gbest, gbest_fit


if __name__ == "__main__":
    print("Swarm Particle (1):")
    print("Input:")
    print("Function = x^2")
    print(f"No of particles = {N_PARTICLES}")
    print(f"Iterations = {ITERATIONS}")
    print(f"c1 = {C1}")
    print(f"c2 = {C2}")
    print(f"range : {LOW} to {HIGH}")
    x, fx = pso(use_inertia=False, seed=SEED_1)
    print("Output:")
    print(f"x = {x:.6f}")
    print(f"F(x) = {fx:.9f}")

    print("\nSwarm Particle (2):")
    print("Input:")
    print("function = x^2")
    print(f"No of particles = {N_PARTICLES}")
    print(f"No of iterations = {ITERATIONS}")
    print(f"Inertia = {W}")
    print(f"Cognitive coeff = {C1}")
    print(f"c2 = {C2}")
    print(f"range = {LOW} to {HIGH}")
    x, fx = pso(use_inertia=True, seed=SEED_2)
    print("Output:")
    print(f"x = {x:.6f}")
    print(f"F(x) = {fx:.9f}")
