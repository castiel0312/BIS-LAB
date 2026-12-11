"""Lab-2 (A): Genetic Algorithm
Maximise f(x) = x^2 for 0 <= x <= 31 using 5-bit binary chromosomes.
"""
import random

# ---- Input ----
POP_SIZE = 10        # population_size
CHROM_LEN = 5        # chromosome_len
GENERATIONS = 50     # generation
P_CROSSOVER = 0.8
P_MUTATION = 0.02
SEED = 1

random.seed(SEED)


def decode(chrom):
    """binary list -> integer x"""
    return int("".join(map(str, chrom)), 2)


def fitness(chrom):
    x = decode(chrom)
    return x * x                      # fitness function f(x) = x^2


def init_population():
    # Step 1: Initialization
    return [[random.randint(0, 1) for _ in range(CHROM_LEN)] for _ in range(POP_SIZE)]


def roulette_wheel(pop, fits):
    # Step 3: Selection (roulette wheel)
    total = sum(fits)
    if total == 0:
        return random.choice(pop)
    r = random.uniform(0, total)
    acc = 0
    for chrom, fit in zip(pop, fits):
        acc += fit
        if acc >= r:
            return chrom[:]
    return pop[-1][:]


def tournament(pop, fits, k=3):
    # Step 3: Selection (tournament)
    picks = random.sample(range(len(pop)), k)
    best = max(picks, key=lambda i: fits[i])
    return pop[best][:]


def crossover(p1, p2):
    # Step 4: Reproduction - single point crossover
    if random.random() < P_CROSSOVER:
        point = random.randint(1, CHROM_LEN - 1)
        return p1[:point] + p2[point:], p2[:point] + p1[point:]
    return p1[:], p2[:]


def mutate(chrom):
    # Step 4: Reproduction - bit-flip mutation
    return [1 - g if random.random() < P_MUTATION else g for g in chrom]


def genetic_algorithm():
    pop = init_population()
    best = max(pop, key=fitness)
    for _ in range(GENERATIONS):
        fits = [fitness(c) for c in pop]                       # Step 2
        new_pop = [max(pop, key=fitness)[:]]                   # keep the best (elitism)
        while len(new_pop) < POP_SIZE:
            if random.random() < 0.5:
                p1, p2 = roulette_wheel(pop, fits), roulette_wheel(pop, fits)
            else:
                p1, p2 = tournament(pop, fits), tournament(pop, fits)
            c1, c2 = crossover(p1, p2)
            new_pop.extend([mutate(c1), mutate(c2)])
        pop = new_pop[:POP_SIZE]                               # Step 5: Replacement
        gen_best = max(pop, key=fitness)
        if fitness(gen_best) > fitness(best):
            best = gen_best[:]
    return best                                                # Step 6: Termination


if __name__ == "__main__":
    print("Input:")
    print("F(x) = x^2")
    print("Range: 0 <= x <= 31")
    print(f"population_size = {POP_SIZE}")
    print(f"chromosome_len = {CHROM_LEN}")
    print(f"generation = {GENERATIONS}")
    best = genetic_algorithm()
    print("\nOutput:")
    print("Best :", "".join(map(str, best)))
    print("x :", decode(best))
    print("F(x) =", fitness(best))
