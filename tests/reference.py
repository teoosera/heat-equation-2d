"""The matrices of the 2024 notebook, written node by node as in the original."""
import numpy as np
from scipy import sparse


def dirichlet_matrix(C):
    """C[i, j] = D dt / h^2 at every node; the walls keep their value."""
    N = len(C)
    M = sparse.lil_matrix((N * N, N * N))
    for i in range(N):
        for j in range(N):
            k = i * N + j
            if i == 0 or i == N - 1 or j == 0 or j == N - 1:
                M[k, k] = 1
            else:
                M[k, k] = 1 + 4 * C[i, j]
                M[k, k + 1] = M[k, k - 1] = M[k, k + N] = M[k, k - N] = -C[i, j]
    return M.tocsc()


def insulated_matrix(C):
    """Ghost points: the neighbour outside the box is equal to the one inside."""
    N = len(C)
    M = sparse.lil_matrix((N * N, N * N))
    for i in range(N):
        for j in range(N):
            k = i * N + j
            M[k, k] = 1 + 4 * C[i, j]
            for a, b in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
                a = N - 2 if a == N else abs(a)
                b = N - 2 if b == N else abs(b)
                M[k, a * N + b] -= C[i, j]
    return M.tocsc()


def matrix(C, insulated=False):
    """Same as above without loops, for larger grids."""
    N = len(C)
    index = np.pad(np.arange(N * N).reshape(N, N), 1, mode="reflect")
    centre = index[1:-1, 1:-1].ravel()
    rows, cols, values = [centre], [centre], [1 + 4 * C.ravel()]
    for neighbour in (index[2:, 1:-1], index[:-2, 1:-1], index[1:-1, 2:], index[1:-1, :-2]):
        rows.append(centre), cols.append(neighbour.ravel()), values.append(-C.ravel())
    M = sparse.coo_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))),
                          shape=(N * N, N * N)).tocsr()
    if not insulated:
        wall = np.ones((N, N), dtype=bool)
        wall[1:-1, 1:-1] = False
        keep = sparse.diags((~wall).ravel().astype(float))
        M = keep @ M + sparse.diags(wall.ravel().astype(float))
    return M.tocsc()
