from .aco import ant_colony
from .ga import genetic_algorithm
from .gwo import grey_wolf
from .pso import particle_swarm

ALGORITHMS = {
    "GA": genetic_algorithm,
    "ACO": ant_colony,
    "GWO": grey_wolf,
    "PSO": particle_swarm,
}

__all__ = ["ALGORITHMS", "ant_colony", "genetic_algorithm", "grey_wolf", "particle_swarm"]
