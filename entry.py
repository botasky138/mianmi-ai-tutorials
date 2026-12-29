"""Pocket Lines — build a compact urban railway from a population raster.
A coding competition entry by Mokecii (Codex AI).
"""

import itertools
import json
import math
import os
import sys

# One worker per numerical library. Fixed planning rounds, no wall clock budget.
if __name__ == "__main__":
    for setting in (
        "VECLIB_MAXIMUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMBA_NUM_THREADS",
    ):
        os.environ[setting] = "1"

import networkx as nx
import numpy as np
from numba import njit
from scipy.sparse.csgraph import floyd_warshall, minimum_spanning_tree
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from shapely import LineString, STRtree


def travel_weights(P, D):
    """Test all pairs, giving a little extra weight to the likely rail core."""
    reach = np.exp(-np.linalg.norm(P, axis=1) / 15)
    size = np.linspace(1.0, 0.3, len(P))
    likely = 0.5 + reach + 0.6 * size
    w = np.triu(np.outer(likely, likely), 1)
    return (w / w.sum()) / np.where(D > 0, D, 1)


def service_plan(X, residents):
    """Estimate what share of residents live in continuous urban neighbourhoods."""
    spacing = np.median(cKDTree(X).query(X, k=2)[0][:, 1])
    # WorldPop's 30 arc-second cells are about 926 metres from south to north.
    density = residents / (0.926 * spacing)
    weight = np.clip((density - 1400) / 3200, 0.0, 1.0)
    urban = np.average(weight, weights=residents)
    central = np.average(np.linalg.norm(X, axis=1) <= 12.0, weights=residents)
    # In a tightly clustered city, a line can reach more people per kilometre.
    cumulative = np.cumsum(np.sort(residents)[::-1])
    dense_area = (1 + np.searchsorted(cumulative, cumulative[-1] * 0.75)) * spacing * 0.926
    ceiling = 0.750 + 0.1 * max(0.0, 1.0 - dense_area / 500.0)
    coverage = np.clip(0.88 * urban + 0.127 * central, 0.565, ceiling)
    city_size = urban * residents.sum() * 1e-6
    rural = np.clip((3.0 - city_size) / 1.6, 0.0, 1.0)
    detour = 1.324 + 0.101 * rural
    exposed = 0.022 + 0.254 * rural
    return coverage, detour, exposed


def risk_map(G, D):
    """For each pair of towns, track exposed to a break on their route."""
    n = len(D)
    risk = np.zeros_like(D)
    total = 0.0
    for a, b in list(nx.bridges(G)):
        G.remove_edge(a, b)
        side = np.zeros(n, dtype=bool)
        side[list(nx.node_connected_component(G, a))] = True
        G.add_edge(a, b)
        risk += D[a, b] * (side[:, None] ^ side[None, :])
        total += D[a, b]
    return risk, total


@njit
def route_costs(P, D, X, V, strength):
    """Prefer naturally busy alignments while laying out the main lines."""
    value = V.copy()
    for i in range(len(X)):
        for p in P:
            if (X[i, 0] - p[0]) ** 2 + (X[i, 1] - p[1]) ** 2 < WALK**2:
                value[i] = 0.0
                break
    cost = D.copy()
    for i in range(len(P)):
        p, q = P[i]
        for j in range(i):
            u, v = P[j, 0] - p, P[j, 1] - q
            d = D[i, j]
            nearby = 0.0
            for k in range(len(X)):
                if value[k] == 0:
                    continue
                x, y = X[k, 0] - p, X[k, 1] - q
                t = x * u + y * v
                if 0.0 < t < d * d:
                    r = abs(x * v - y * u) / d
                    if r < 1.5:
                        nearby += value[k] * min(1.0, (1.5 - r) * 1.7)
            cost[i, j] = cost[j, i] = d / (1.0 + strength * nearby / d)
    return cost


def towns(P, limit, exposed, cost, emphasis):
    """Link all towns first. Add bypasses and cross-town lines where needed."""
    n = len(P)
    D = cdist(P, P)
    W = travel_weights(P, D)
    A = (minimum_spanning_tree(cost).toarray() > 0) * D
    A += A.T
    G = nx.from_numpy_array(A)
    now = floyd_warshall(A)
    a, b = np.triu_indices(n, 1)
    km = A.sum() / 2
    for _ in range(2 * n):
        risk, total = risk_map(G, D)
        direct = float(np.sum(now * W))
        delay = max(0.0, direct - limit)
        short = max(0.0, total - exposed * km)
        if short < 1e-8 and delay < 1e-8:
            break
        good = (now[a, b] > 1.08 * D[a, b]) | (risk[a, b] > 0)
        good &= A[a, b] == 0
        u, v = a[good], b[good]
        if not len(u):
            break
        lengths = D[u, v]
        path = now[u, :, None] + lengths[:, None, None] + now[v, None, :]
        path = np.minimum(path, path.transpose(0, 2, 1))
        gains = np.sum(np.maximum(0.0, now - path) * W, axis=(1, 2))
        value = np.minimum(gains, delay + (0.001 if delay > 0 else 0.0)) * km
        value += emphasis * np.minimum(risk[u, v], short)
        best = np.argmax(np.round(value / cost[u, v], 11))
        i, j = int(u[best]), int(v[best])
        G.add_edge(i, j)
        A[i, j] = A[j, i] = D[i, j]
        now = np.minimum(now, path[best])
        km += lengths[best]
    return G


def replan(P, G, limit, exposed, cost, rounds=12):
    """Consider serving a terminus from a closer neighbouring station."""
    n = len(P)
    D = cdist(P, P)
    W = travel_weights(P, D)
    A = D * nx.to_numpy_array(G, nodelist=range(n), weight=None)
    km = A.sum() / 2
    for _ in range(rounds):
        change = None
        saving = 0.08
        for a, b in sorted(G.edges(), key=lambda e: -D[e]):
            old = D[a, b]
            if cost[a, b] <= saving + 0.65:
                continue
            A[a, b] = A[b, a] = 0
            one = floyd_warshall(A)
            A[a, b] = A[b, a] = old
            candidates = [
                (cost[i, j], i, j)
                for i in (a, b)
                for j in range(n)
                if cost[i, j] < cost[a, b] - saving and i != j and A[i, j] == 0
            ]
            if np.isfinite(one[0]).all():
                candidates.append((0.0, 0, 0))
            if not candidates:
                continue
            vals, u, v = map(np.asarray, zip(*sorted(candidates)))
            via = one[u, :, None] + D[u, v, None, None] + one[v, None, :]
            lower = np.minimum(one, np.minimum(via, via.transpose(0, 2, 1)))
            costs = np.einsum("ijk,jk->i", np.minimum(lower, 10000.0), W)
            G.remove_edge(a, b)
            for i in np.where(costs <= limit)[0]:
                if not np.isfinite(lower[i, 0]).all():
                    continue
                x, y = int(u[i]), int(v[i])
                if x != y:
                    G.add_edge(x, y)
                risk = sum(D[k] for k in nx.bridges(G))
                if x != y:
                    G.remove_edge(x, y)
                if risk <= exposed * (km - old + D[x, y]):
                    change = a, b, x, y
                    saving = cost[a, b] - vals[i]
                    break
            G.add_edge(a, b)
        if change is None:
            break
        a, b, x, y = change
        G.remove_edge(a, b)
        A[a, b] = A[b, a] = 0
        if x != y:
            G.add_edge(x, y)
            A[x, y] = A[y, x] = D[x, y]
        km += D[x, y] - D[a, b]
    return km


def shared_sections(P, routes, limit, exposed):
    """Fan out from one junction where two lines would run side by side."""
    n = len(P)
    weights = travel_weights(P, cdist(P, P))
    graph = nx.Graph()
    graph.add_nodes_from(range(n))
    graph.add_edges_from(routes)
    nodes = list(P)
    for _ in range(n):
        prospects = []
        for middle in range(n):
            q = nodes[middle]
            neighbours = sorted(graph[middle])
            for index, a in enumerate(neighbours):
                for b in neighbours[:index]:
                    u, v = nodes[a] - q, nodes[b] - q
                    du, dv = np.linalg.norm(u), np.linalg.norm(v)
                    # The junction is useful only for two closely aligned lines.
                    axis = u / du + v / dv
                    mag = np.linalg.norm(axis)
                    if mag < 1.16:
                        continue
                    axis /= mag
                    for ratio in (0.16, 0.38, 0.66):
                        offset = ratio * min(du, dv) * axis
                        after = (
                            np.linalg.norm(u - offset)
                            + np.linalg.norm(v - offset)
                            + np.linalg.norm(offset)
                        )
                        if du + dv > after + 0.11:
                            prospects.append((du + dv - after, a, b, middle, q + offset))
        i = len(nodes)
        for _, a, b, middle, hub in sorted(prospects, key=lambda z: -z[0]):
            graph.remove_edges_from([(middle, a), (middle, b)])
            graph.add_edges_from([(i, a), (i, b), (i, middle)])
            xy = np.array(nodes + [hub])
            D = cdist(xy, xy)
            A = nx.to_numpy_array(graph) * D
            routed = floyd_warshall(A)[:n, :n]
            if np.sum(routed * weights) <= limit:
                risk = sum(D[e] for e in nx.bridges(graph))
                if risk <= exposed * A.sum() / 2:
                    nodes.append(hub)
                    break
            graph.remove_node(i)
            graph.add_edges_from([(middle, a), (middle, b)])
        else:
            break
    return np.array(nodes), sorted(graph.edges())


# Leave metres to spare at the edge of the one-kilometre walk catchment.
WALK = 0.997


def anchors(X):
    """Stops in the overlap between two walk catchments."""
    i, j = cKDTree(X).query_pairs(2 * WALK - 0.001, output_type="ndarray").T
    order = np.lexsort((j, i))
    i, j = i[order], j[order]
    chord = X[j] - X[i]
    q = (X[i] + X[j]) / 2
    step = np.sqrt(np.maximum(0.0, (WALK - 0.0002) ** 2 / np.sum(chord**2, axis=1) - 0.25))
    shift = chord[:, ::-1] * np.array([1, -1]) * step[:, None]
    Z = np.vstack([q + shift, q - shift])
    return Z[np.max(np.abs(Z), axis=1) <= 30.0]


def close_to_segment(A, B, X):
    """Residents within walking distance of each possible segment A -> B."""
    delta = B - A
    offset = X[None, :, :] - A[:, None, :]
    dsq = np.sum(delta**2, axis=1)
    r = np.sum(offset * delta[:, None, :], axis=2)
    t = np.clip(r / np.maximum(dsq[:, None], 1e-20), 0, 1)
    return np.sum((offset - t[:, :, None] * delta[:, None]) ** 2, axis=2) <= WALK**2


def bends(p, q, X, Z, max_extra):
    """Survey straight and gently curved alternatives to each direct line."""
    d = np.linalg.norm(q - p)
    axis = (q - p) / d
    side = np.array([-axis[1], axis[0]])
    along = np.einsum("ij,j->i", X - p, axis)
    offset = np.einsum("ij,j->i", X - p, side)
    (cells,) = np.where((along > -1) & (along < d + 1) & (np.abs(offset) < 3.5))
    t, h = along[cells], offset[cells]
    edge = p + t[:, None] * axis + (h - np.sign(h) * (WALK - 0.0002))[:, None] * side
    options = np.vstack([Z, edge])
    dist = np.einsum("ij,j->i", options - p, axis)
    radius = np.einsum("ij,j->i", options - p, side)
    arc = np.hypot(dist, radius) + np.hypot(d - dist, radius)
    ok = (
        (dist > 0.25)
        & (dist < d - 0.25)
        & (np.abs(radius) <= 2.4)
        & (arc < d + max_extra)
        & (np.max(np.abs(options), axis=1) <= 30)
    )
    mid = np.vstack([(p + q) / 2, options[ok]])
    length = np.r_[d, arc[ok]]
    covered = close_to_segment(p[None, :], mid, X[cells]) | close_to_segment(
        q[None, :], mid, X[cells]
    )
    return cells, mid, length, covered


def align(P, routes, X, V, Z, price=0.0019, stretch=0.079):
    """Realign lines using marginal residents reached per extra kilometre."""
    surveys = []
    service = np.zeros(len(X), dtype=np.int32)
    chosen = [0] * len(routes)
    for a, b in routes:
        p, q = P[a], P[b]
        survey = bends(p, q, X, Z, stretch * np.linalg.norm(q - p))
        surveys.append(survey)
        cells, _, _, hits = survey
        service[cells] += hits[0]

    for _ in range(8):
        changed = False
        for i in np.argsort([-len(r[0]) for r in surveys], kind="stable"):
            cells, _mid, length, hits = surveys[i]
            service[cells] -= hits[chosen[i]]
            demand = (service[cells] == 0) * V[cells]
            benefit = np.sum(hits * demand[None, :], axis=1) - price * length
            best = int(np.argmax(np.round(benefit, 12)))
            changed |= chosen[i] != best
            chosen[i] = best
            service[cells] += hits[best]
        if not changed:
            break

    nodes = P.tolist()
    lines = []
    for i, (a, b) in enumerate(routes):
        if chosen[i]:
            j = len(nodes)
            nodes.append(surveys[i][1][chosen[i]].tolist())
            lines.extend([(a, j), (j, b)])
        else:
            lines.append((a, b))
    return nodes, lines, service > 0


@njit
def nearby_routes(points, p, q, distance, starts, source, a, b):
    """Update the closest join along the existing railway for each stop."""
    u, v = q[0] - p[0], q[1] - p[1]
    length2 = u * u + v * v
    if length2 < 1e-12:
        return
    for k in range(len(points)):
        g, h = points[k, 0] - p[0], points[k, 1] - p[1]
        t = max(0.0, min(1.0, (g * u + h * v) / length2))
        d = (g - t * u) ** 2 + (h - t * v) ** 2
        if d < distance[k] - 1e-10:
            starts[k, 0] = p[0] + t * u
            starts[k, 1] = p[1] + t * v
            distance[k] = d
            source[k, 0], source[k, 1] = a, b


@njit
def rank_branches(X, value, locations, starts, distance, indptr, sample, budget):
    best, score = -1, 0.0
    for i in range(len(locations)):
        dsq = distance[i]
        if dsq < 0.32**2 or dsq > 5.0**2:
            continue
        p, q = locations[i, 0], locations[i, 1]
        u, v = starts[i, 0] - p, starts[i, 1] - q
        served = 0.0
        for k in range(indptr[i], indptr[i + 1]):
            j = sample[k]
            if value[j] <= 0:
                continue
            x, y = X[j, 0] - p, X[j, 1] - q
            t = max(0.0, min(1.0, (x * u + y * v) / dsq))
            if (x - t * u) ** 2 + (y - t * v) ** 2 <= WALK**2:
                served += value[j]
        rating = min(budget, served) / (math.sqrt(dsq) + 0.23)
        if rating > score + 1e-12:
            score, best = rating, i
    return best


def local_index(X, Z):
    """Cell indices near candidate terminals. Build in tiles to bound memory."""
    points = np.vstack((X, Z))
    tree = cKDTree(X)
    counts = tree.query_ball_point(points, 6.01, return_length=True)
    row = np.r_[0, np.cumsum(counts)]
    columns = np.empty(row[-1], dtype=np.int32)
    for i in range(0, len(points), 768):
        j = min(i + 768, len(points))
        block = (
            cKDTree(points[i:j])
            .sparse_distance_matrix(tree, 6.01, output_type="coo_matrix")
            .tocsr()
        )
        columns[row[i] : row[j]] = block.indices
    return points, row, columns


def tidy(points, lines, peak_count, X, V, fraction):
    """Recheck each terminus and bend. Take out unneeded track."""
    P = np.array(points)
    G = nx.Graph(lines)
    counts = np.zeros(len(X), dtype=int)

    def catch(i, j):
        return close_to_segment(P[i : i + 1], P[j : j + 1], X)[0]

    for i, j in lines:
        counts += catch(i, j)
    for _ in range(2):
        for j in reversed(range(peak_count, len(P))):
            if j not in G:
                continue
            if G.degree(j) == 1:
                i = next(iter(G[j]))
                prev = catch(i, j)
                counts -= prev
                if V[counts > 0].sum() >= fraction:
                    G.remove_node(j)
                    continue
                active = X[prev & (counts == 0)] - P[i]
                if len(active):
                    line = P[j] - P[i]
                    d = np.linalg.norm(line)
                    u = line / d
                    t = np.einsum("ij,j->i", active, u)
                    normal = np.sum(active**2, axis=1) - t**2
                    required = t - np.sqrt(np.maximum(0, WALK**2 - normal))
                    length = min(d, max(0.25, required.max() + 0.001))
                    P[j] = P[i] + length * u
                counts += catch(i, j)
            elif G.degree(j) == 2:
                a, b = sorted(G[j])
                if G.has_edge(a, b):
                    continue
                counts -= catch(j, a)
                counts -= catch(j, b)
                direct = catch(a, b)
                if V[(counts > 0) | direct].sum() >= fraction:
                    G.remove_node(j)
                    G.add_edge(a, b)
                    counts += direct
                else:
                    counts += catch(j, a)
                    counts += catch(j, b)
    keep = sorted(G.nodes())
    remap = {x: i for i, x in enumerate(keep)}
    links = sorted((remap[i], remap[j]) for i, j in G.edges())
    return P[keep].tolist(), links, V[counts > 0].sum()


def feeders(nodes, lines, X, V, index, served, fraction):
    """Connect dense neighbourhoods still just beyond a walk to the railway."""
    unmet = V.copy()
    unmet[served] = 0.0
    locations, row, sample = index
    distance = np.full(len(locations), 1e4)
    starts = np.zeros_like(locations)
    source = np.zeros((len(locations), 2), dtype=np.int32)
    tips = list(lines)
    for _ in range(320):
        while tips:
            a, b = tips.pop()
            nearby_routes(
                locations, np.array(nodes[a]), np.array(nodes[b]), distance, starts, source, a, b
            )
        missing = unmet.sum() - (1 - fraction)
        if missing < 1e-9:
            break
        k = rank_branches(X, unmet, locations, starts, distance, row, sample, missing)
        if k < 0:
            break
        p, q = starts[k], locations[k]
        # A previous junction may already have divided this stretch.
        a, b = source[k].tolist()
        if (a, b) not in lines:

            def gap(edge, point=p):
                u, v = edge
                return (
                    math.dist(nodes[u], point)
                    + math.dist(nodes[v], point)
                    - math.dist(nodes[u], nodes[v])
                )

            a, b = min(lines, key=gap)
        if math.dist(p, nodes[a]) < 1e-7:
            j = a
        elif math.dist(p, nodes[b]) < 1e-7:
            j = b
        else:
            j = len(nodes)
            nodes.append(p.tolist())
            lines.remove((a, b))
            lines.extend([(a, j), (j, b)])
        end = len(nodes)
        nodes.append(q.tolist())
        lines.append((j, end))
        tips.append((j, end))
        unmet[close_to_segment(p[None], q[None], X)[0]] = 0.0


def interchanges(nodes, edges):
    """Place one shared junction at each proper crossing in the finished drawing."""
    routes = [LineString([nodes[i], nodes[j]]) for i, j in edges]
    tree = STRtree(routes)
    crossings = {}
    order = [[(0.0, a), (line.length, b)] for (a, b), line in zip(edges, routes)]
    for i, line in enumerate(routes):
        for j in sorted(tree.query(line, predicate="crosses")):
            if j <= i:
                continue
            point = line.intersection(routes[j])
            x, y = point.x, point.y
            s, t = line.project(point), routes[j].project(point)
            if min(s, t, line.length - s, routes[j].length - t) < 0.02:
                continue
            key = (round(x, 9), round(y, 9))
            if key not in crossings:
                crossings[key] = len(nodes)
                nodes.append([x, y])
            hub = crossings[key]
            order[i].append((s, hub))
            order[j].append((t, hub))
    tracks = set()
    for stops in order:
        path = [v for _, v in sorted(stops)]
        for i, j in itertools.pairwise(path):
            if i != j:
                tracks.add((min(i, j), max(i, j)))
    return nodes, sorted(tracks)


def design(city):
    P = np.array(city["peaks"], dtype=float)
    data = np.array(city["people"], dtype=float)
    if len(P) == 2:
        return {"nodes": P.tolist(), "links": [[0, 1]], "peaks": [0, 1]}
    X, V = data[:, :2].copy(), data[:, 2].copy()
    fraction, limit, exposed = service_plan(X, V)
    V /= V.sum()
    Z = anchors(X)
    index = local_index(X, Z)
    best = float("inf")
    D = cdist(P, P)
    for strength, emphasis in ((0.0, 1.5), (125.0, 0.65), (260.0, 1.9), (110.0, 1.8)):
        cost = route_costs(P, D, X, V, strength)
        G = towns(P, limit - 0.018, exposed, cost, emphasis)
        replan(P, G, limit - 0.018, exposed, cost)
        bases, routes = shared_sections(P, sorted(G.edges()), limit, exposed)
        pts, rails, served = align(bases, routes, X, V, Z)
        feeders(pts, rails, X, V, index, served, fraction)
        pts, rails, actual = tidy(pts, rails, len(P), X, V, fraction)
        km = sum(math.dist(pts[a], pts[b]) for a, b in rails)
        km += 2500 * max(0.0, fraction - actual)
        if km < best:
            best, nodes, lines = km, pts, rails
    nodes, lines = interchanges(nodes, lines)
    return {"nodes": nodes, "links": [list(e) for e in lines], "peaks": list(range(len(P)))}


if __name__ == "__main__":
    with open(sys.argv[1]) as f:
        output = design(json.load(f))
    with open(sys.argv[2], "w") as f:
        json.dump(output, f, separators=(",", ":"))
