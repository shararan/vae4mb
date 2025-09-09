import cvxpy as cp
import numpy as np
from scipy.linalg import sqrtm


def goemann_williamson(n, edges, has_weights=False):
    """
    Goemann-Williamson's algorithm for solving the MAXCUT problem

    Arguments:
        n (int): The number of vertices in the graph
        edges (list): List containing the tuples of vertices with edges between them

    Returns:

    """

    X = cp.Variable((n, n), symmetric=True)
    constraints = [X >> 0]
    constraints += [cp.diag(X) == 1]

    if has_weights:
        objective = sum(0.5 * (1 - X[i, j]) for (i, j, _) in edges)
    else:
        objective = sum(0.5 * (1 - X[i, j]) for (i, j) in edges)
    prob = cp.Problem(cp.Maximize(objective), constraints)
    prob.solve()

    return X.value
