import os
import numpy as np

from nsga2 import (
    InitializePopulation,
    EvaluateAgainstObjectiveFunctions,
    FastNonDominatedSort,
    CrowdingDistanceAssignment,
    SelectParentsByRankAndDistance,
    CrossoverAndMutation
)
from portfolio import NUM_ASSETS
from visualization import export_and_plot

POPULATION_SIZE = 50
GENERATIONS = 100
PC = 0.9
PM = 0.1

OUTPUT_DIR = "results"
os.makedirs(OUTPUT_DIR, exist_ok=True)

np.random.seed(42)

Population = InitializePopulation(POPULATION_SIZE, NUM_ASSETS)
EvaluateAgainstObjectiveFunctions(Population)

Fronts = FastNonDominatedSort(Population)
for front in Fronts:
    CrowdingDistanceAssignment(front)

Selected = SelectParentsByRankAndDistance(Population, POPULATION_SIZE)
Children = CrossoverAndMutation(Selected, PC, PM)

for _ in range(GENERATIONS):
    EvaluateAgainstObjectiveFunctions(Children)

    Union = Population + Children
    Fronts = FastNonDominatedSort(Union)

    Parents = []
    for front in Fronts:
        CrowdingDistanceAssignment(front)

        if len(Parents) + len(front) <= POPULATION_SIZE:
            Parents.extend(front)
        else:
            front.sort(key=lambda x: -x["crowding_distance"])
            Parents.extend(front[:POPULATION_SIZE - len(Parents)])
            break

    Selected = SelectParentsByRankAndDistance(Parents, POPULATION_SIZE)
    Population = Parents
    Children = CrossoverAndMutation(Selected, PC, PM)

Fronts_final = FastNonDominatedSort(Population)
pareto_front = Fronts_final[0]
CrowdingDistanceAssignment(pareto_front)

export_and_plot(pareto_front, output_dir=OUTPUT_DIR)

print(f"Rezultatele au fost salvate in: {OUTPUT_DIR}.")