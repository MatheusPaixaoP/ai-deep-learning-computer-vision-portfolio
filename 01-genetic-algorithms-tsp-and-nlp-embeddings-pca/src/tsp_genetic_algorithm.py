"""
Genetic Algorithm Optimization for the Traveling Salesperson Problem (TSP)
Author: Matheus Paixão
Domain: Evolutionary Computation & Heuristic Optimization

Solves the Traveling Salesperson Problem for 100 random coordinate cities
using an order-based chromosome representation, Order Crossover (OX), swap mutation,
and elitism over 10,000 generations.
"""

import random
import math
import matplotlib.pyplot as plt
from typing import List, Tuple

NUM_CITIES = 100
POP_SIZE = 100
GENERATIONS = 10000
MUTATION_RATE = 0.01

random.seed(42)

# Generate 100 random cities in a 100x100 2D space
CITIES = [(random.uniform(0, 100), random.uniform(0, 100)) for _ in range(NUM_CITIES)]
INITIAL_CITY = random.randint(0, NUM_CITIES - 1)


def euclidean_distance(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    """Calculates Euclidean distance between two 2D points."""
    return math.sqrt((a[0] - b[0])**2 + (a[1] - b[1])**2)


def tour_distance(perm: List[int]) -> float:
    """Calculates total closed tour distance starting and ending at INITIAL_CITY."""
    full_tour = [INITIAL_CITY] + perm + [INITIAL_CITY]
    dist = 0.0
    for i in range(len(full_tour) - 1):
        dist += euclidean_distance(CITIES[full_tour[i]], CITIES[full_tour[i+1]])
    return dist


def fitness(perm: List[int]) -> float:
    """Fitness function (negative distance for maximization)."""
    return -tour_distance(perm)


def initialize_population() -> List[List[int]]:
    """Creates initial population of random city permutations excluding INITIAL_CITY."""
    all_cities = list(range(NUM_CITIES))
    all_cities.remove(INITIAL_CITY)
    pop = []
    for _ in range(POP_SIZE):
        indiv = all_cities[:]
        random.shuffle(indiv)
        pop.append(indiv)
    return pop


def evaluate_population(pop: List[List[int]]) -> List[float]:
    """Evaluates fitness for all individuals in population."""
    return [fitness(ind) for ind in pop]


def preserve_best(pop: List[List[int]], next_pop: List[List[int]]) -> None:
    """Elitism: Preserves the single best individual from current generation."""
    scores = evaluate_population(pop)
    sorted_pop = [ind for _, ind in sorted(zip(scores, pop), key=lambda t: t[0], reverse=True)]
    next_pop.append(sorted_pop[0])


def crossover_ox(parent1: List[int], parent2: List[int]) -> List[int]:
    """Order Crossover (OX) operator preserving valid permutation chromosomes."""
    n = len(parent1)
    i, j = sorted(random.sample(range(n), 2))
    child = [None] * n
    child[i:j+1] = parent1[i:j+1]
    
    pos = (j + 1) % n
    for k in range(n):
        gene = parent2[(j + 1 + k) % n]
        if gene not in child:
            child[pos] = gene
            pos = (pos + 1) % n
    return child


def apply_crossover(pop: List[List[int]], count: int, next_pop: List[List[int]]) -> None:
    """Applies crossover to generate new individuals for next population."""
    target_size = len(next_pop) + count
    while len(next_pop) < target_size:
        idx_a = random.randrange(len(pop))
        idx_b = random.randrange(len(pop))
        while idx_a == idx_b:
            idx_b = random.randrange(len(pop))
        
        p1, p2 = pop[idx_a], pop[idx_b]
        c1 = crossover_ox(p1, p2)
        next_pop.append(c1)
        if len(next_pop) < target_size:
            c2 = crossover_ox(p2, p1)
            next_pop.append(c2)


def apply_mutation(pop: List[List[int]], count: int, next_pop: List[List[int]]) -> None:
    """Applies swap mutation on selected individuals."""
    target_size = len(next_pop) + count
    while len(next_pop) < target_size:
        idx = random.randrange(len(pop))
        mutant = pop[idx][:]
        a, b = random.sample(range(len(mutant)), 2)
        mutant[a], mutant[b] = mutant[b], mutant[a]
        next_pop.append(mutant)


def plot_tour(cities: List[Tuple[float, float]], initial_city_idx: int, best_tour_perm: List[int], title: str, filename: str):
    """Plots 2D cities and the connected TSP tour path."""
    full_tour = [initial_city_idx] + best_tour_perm + [initial_city_idx]
    xs = [cities[i][0] for i in full_tour]
    ys = [cities[i][1] for i in full_tour]

    plt.figure(figsize=(8, 8))
    cx = [c[0] for c in cities]
    cy = [c[1] for c in cities]
    
    plt.scatter(cx, cy, c='blue', s=25, label='Cities')
    plt.scatter(cities[initial_city_idx][0], cities[initial_city_idx][1], c='red', s=80, label='Start City', zorder=5)
    plt.plot(xs, ys, c='green', linewidth=1.2, label='Tour Path')
    
    plt.xlim(0, 100)
    plt.ylim(0, 100)
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close()


def run_genetic_algorithm():
    """Main execution loop for 100-city TSP Genetic Algorithm optimization."""
    pop = initialize_population()
    initial_best_tour = pop[0]
    initial_dist = tour_distance(initial_best_tour)
    print(f"[+] Initial Random Generation Best Distance: {initial_dist:.4f}")
    
    plot_tour(CITIES, INITIAL_CITY, initial_best_tour, f"Initial TSP Tour (Distance: {initial_dist:.2f})", "initial_tsp_tour.png")
    
    generation_counter = GENERATIONS
    current_pop = pop
    
    while generation_counter > 0:
        next_pop = []
        preserve_best(current_pop, next_pop)
        apply_crossover(current_pop, 90, next_pop)
        apply_mutation(current_pop, 9, next_pop)
        
        generation_counter -= 1
        
        scores = evaluate_population(next_pop)
        sorted_pairs = sorted(zip(scores, next_pop), key=lambda t: t[0], reverse=True)
        current_pop = [p[1] for p in sorted_pairs]
        
        if generation_counter % 1000 == 0:
            best_dist = -sorted_pairs[0][0]
            gen_idx = GENERATIONS - generation_counter
            print(f"-> Generation {gen_idx:5d}: Best Tour Distance = {best_dist:.4f}")
            
    final_best_tour = current_pop[0]
    final_dist = tour_distance(final_best_tour)
    print(f"\n[+] Optimization Complete! Final Best Tour Distance: {final_dist:.4f}")
    plot_tour(CITIES, INITIAL_CITY, final_best_tour, f"Optimized TSP Tour (10,000 Generations - Distance: {final_dist:.2f})", "final_tsp_tour.png")


if __name__ == "__main__":
    run_genetic_algorithm()
