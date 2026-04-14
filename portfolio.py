import numpy as np

NUM_ASSETS = 4

expected_returns = np.array([0.05, 0.07, 0.10, 0.12])

cov_matrix = np.array([
    [0.010, 0.002, 0.001, 0.002],
    [0.002, 0.015, 0.003, 0.002],
    [0.001, 0.003, 0.020, 0.004],
    [0.002, 0.002, 0.004, 0.025]
])

def calculate_return(weights):
    return float(np.dot(weights, expected_returns))

def calculate_risk(weights):
    variance = float(np.dot(weights.T, np.dot(cov_matrix, weights)))
    return float(np.sqrt(max(variance, 0.0)))
