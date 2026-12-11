"""Lab-5: Gene Expression Algorithm
Objective: f(x) = sum_i x_i^2   (minimise)

Each individual is a binary genetic sequence.  "Gene expression" translates every bit-segment
into a real number:
    m   = sum_k b_k * 2^(b-1-k)
    x_i = L + m / (2^b - 1) * (U - L)
"""
import random
import numpy as np
import matplotlib.pyplot as plt

# ---- Parameters ----
POP_SIZE = 30
N_GENES = 5            # number of genes (= dimensions)
BITS = 12              # bits per gene
MUTATION_RATE = 0.01
CROSSOVER_RATE = 0.8
GENERATIONS = 100
LOW, HIGH = -10.0, 10.0
SEED = 1

random.seed(SEED)


def express(chrom):
    """Gene expression: binary segments -> real valued variables."""
    xs = []
    for g in range(N_GENES):
        seg = chrom[g * BITS:(g + 1) * BITS]
        m = sum(bit * 2 ** (BITS - 1 - k) for k, bit in enumerate(seg))
        xs.append(LOW + m / (2 ** BITS - 1) * (HIGH - LOW))
    return xs


def fitness(chrom):
    return sum(x * x for x in express(chrom))


def tournament(pop, fits, k=3):
    picks = random.sample(range(len(pop)), k)
    return pop[min(picks, key=lambda i: fits[i])][:]           # pick the one with best fitness


def crossover(a, b):
    if random.random() < CROSSOVER_RATE:
        cut = random.randint(1, len(a) - 1)                     # random cut and replacement
        return a[:cut] + b[cut:], b[:cut] + a[cut:]
    return a[:], b[:]


def mutate(c):
    return [1 - bit if random.random() < MUTATION_RATE else bit for bit in c]


def gene_expression_algorithm():
    L = N_GENES * BITS
    pop = [[random.randint(0, 1) for _ in range(L)] for _ in range(POP_SIZE)]   # random binary sequences
    fits = [fitness(c) for c in pop]
    gbest = min(fits)
    gbest_chrom = pop[fits.index(gbest)][:]
    history = []
    for gen in range(1, GENERATIONS + 1):
        parents = [tournament(pop, fits) for _ in range(POP_SIZE)]    # 7.1 select parents
        children = []
        for i in range(0, POP_SIZE, 2):
            c1, c2 = crossover(parents[i], parents[(i + 1) % POP_SIZE])   # 7.2 crossover
            children += [mutate(c1), mutate(c2)]                          # 7.3 mutation
        children = children[:POP_SIZE]
        children[0] = gbest_chrom[:]                                      # 7.4 elitism
        pop = children
        fits = [fitness(c) for c in pop]                                  # 7.5 fitness by gene expression
        if min(fits) < gbest:                                             # 7.6 update global best
            gbest = min(fits)
            gbest_chrom = pop[fits.index(gbest)][:]
        history.append(gbest)
        if gen == 1 or gen == GENERATIONS:
            print(f"generation: {gen}/{GENERATIONS}, best: {gbest:.4f}")
    return gbest, history


if __name__ == "__main__":
    print("Code Output:")
    gbest, hist = gene_expression_algorithm()
    plt.plot(range(1, GENERATIONS + 1), hist)
    plt.xlabel("Generation")
    plt.ylabel("Best fitness")
    plt.title("Gene Expression Algorithm - convergence")
    plt.savefig("gea_convergence.png", dpi=120)
    plt.show()
