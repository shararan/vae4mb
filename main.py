from gw import *
from rounding import *
from benchmarking import *

np.set_printoptions(linewidth=np.inf, threshold=np.inf, precision=4, suppress=True)

# n = 4
# edges = [(0, 1), (1, 2), (2, 3), (1, 3), (0, 3)]
# n = 4

#       0 --- 1 --- 2
#         \   |    /
#          \  |   /
#           \ |  /
#             3

# X = goemann_williamson(n, edges)

# print(X)

# miniature_rounding(X, edges, n, delta=0.1, d=3)

n = 15
graphs = generate_random_graphs(n, 100)

brute_sols = compute_max_cuts_brute_force(graphs)
print("brute done!")
gw_sols = compute_max_cuts_gw(n, graphs, has_weights=True)
print("gw done!")
mb_sols = compute_max_cuts_mb(n, graphs, delta=0.2, d=n // 2)


ratios_hyperplane = [gw / bf for gw, bf in zip(gw_sols, brute_sols)]
ratios_mb = [mb / bf for mb, bf in zip(mb_sols, brute_sols)]
print("SDP(G)/Opt(G) is: ", np.mean(ratios_hyperplane))
print("MB(G)/Opt(G) is: ", np.mean(ratios_mb))
