import numpy as np
from utils import normalize, dominates
from portfolio import calculate_return, calculate_risk

def InitializePopulation(population_size, problem_size):
    population = []
    for _ in range(population_size):
        x = normalize(np.random.rand(problem_size))
        population.append({
            "x": x,
            "objectives": None,
            "rank": None,
            "crowding_distance": 0.0
        })
    return population

def EvaluateAgainstObjectiveFunctions(population):
    for ind in population:
        w = ind["x"]
        ret = calculate_return(w)
        risk = calculate_risk(w)
        ind["objectives"] = [-ret, risk]

def FastNonDominatedSort(population):
    fronts = [[]]
    S = {}
    n = {}

    for i, p in enumerate(population):
        S[i] = []
        n[i] = 0
        for j, q in enumerate(population):
            if i == j:
                continue
            if dominates(p, q):
                S[i].append(j)
            elif dominates(q, p):
                n[i] += 1

        if n[i] == 0:
            p["rank"] = 0
            fronts[0].append(i)

    k = 0
    while fronts[k]:
        next_front = []
        for i in fronts[k]:
            for j in S[i]:
                n[j] -= 1
                if n[j] == 0:
                    population[j]["rank"] = k + 1
                    next_front.append(j)
        k += 1
        fronts.append(next_front)

    final_fronts = []
    for front in fronts[:-1]:
        final_fronts.append([population[i] for i in front])

    return final_fronts

def CrowdingDistanceAssignment(front):
    if len(front) == 0:
        return

    num_objectives = 2
    for ind in front:
        ind["crowding_distance"] = 0.0

    for m in range(num_objectives):
        front.sort(key=lambda x: x["objectives"][m])
        front[0]["crowding_distance"] = float("inf")
        front[-1]["crowding_distance"] = float("inf")

        min_obj = front[0]["objectives"][m]
        max_obj = front[-1]["objectives"][m]

        if max_obj == min_obj:
            continue

        for i in range(1, len(front) - 1):
            front[i]["crowding_distance"] += (
                                                     front[i + 1]["objectives"][m] -
                                                     front[i - 1]["objectives"][m]
                                             ) / (max_obj - min_obj)

def SelectParentsByRankAndDistance(population, population_size):
    selected = []
    while len(selected) < population_size:
        a, b = np.random.choice(population, 2, replace=False)
        if (a["rank"], -a["crowding_distance"]) < (b["rank"], -b["crowding_distance"]):
            selected.append(a)
        else:
            selected.append(b)
    return selected

def CrossoverAndMutation(selected, pc, pm):
    children = []

    for i in range(0, len(selected), 2):
        p1 = selected[i]["x"]
        p2 = selected[(i + 1) % len(selected)]["x"]

        if np.random.rand() < pc:
            alpha = np.random.rand()
            c1 = alpha * p1 + (1 - alpha) * p2
            c2 = alpha * p2 + (1 - alpha) * p1
        else:
            c1, c2 = p1.copy(), p2.copy()

        for child in (c1, c2):
            if np.random.rand() < pm:
                idx = np.random.randint(len(child))
                child[idx] += np.random.normal(0.0, 0.05)

            child = normalize(child)

            children.append({
                "x": child,
                "objectives": None,
                "rank": None,
                "crowding_distance": 0.0
            })

    return children
