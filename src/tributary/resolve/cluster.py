"""Clustering: connected components of the match graph, then chain-splitting.

Connected components are transitive: A~B and B~C put A and C together even if A and C
clearly differ (a "chain"). For each component with 3+ members we compute its cohesion,
the *minimum* pairwise match probability inside it. If that is below the cohesion
threshold, the component is re-clustered with average-linkage agglomeration (merge the
two closest groups while their average similarity is >= the merge threshold).
Must-link groups start merged; cannot-link pairs can never end up in the same cluster.
"""

from __future__ import annotations

from collections.abc import Callable
from itertools import combinations

SimFn = Callable[[int, int], float]


class UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def connected_components(n: int, edges: list[tuple[int, int]]) -> list[list[int]]:
    uf = UnionFind(n)
    for a, b in edges:
        uf.union(a, b)
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(uf.find(i), []).append(i)
    return sorted(groups.values(), key=lambda g: g[0])


def cohesion(members: list[int], sim: SimFn) -> float:
    if len(members) < 2:
        return 1.0
    return min(sim(a, b) for a, b in combinations(members, 2))


def average_linkage(
    members: list[int],
    sim: SimFn,
    threshold: float,
    must_link: set[frozenset[int]] | None = None,
    cannot_link: set[frozenset[int]] | None = None,
) -> list[list[int]]:
    must_link = must_link or set()
    cannot_link = cannot_link or set()
    # start from singletons, pre-merging must-link pairs
    uf = UnionFind(len(members))
    pos = {m: i for i, m in enumerate(members)}
    for pair in must_link:
        a, b = tuple(pair)
        if a in pos and b in pos:
            uf.union(pos[a], pos[b])
    groups: dict[int, list[int]] = {}
    for m in members:
        groups.setdefault(uf.find(pos[m]), []).append(m)
    clusters = list(groups.values())
    cache: dict[tuple[int, int], float] = {}

    def s(a: int, b: int) -> float:
        key = (a, b) if a < b else (b, a)
        if key not in cache:
            cache[key] = sim(*key)
        return cache[key]

    def blocked(x: list[int], y: list[int]) -> bool:
        return any(frozenset((a, b)) in cannot_link for a in x for b in y)

    while len(clusters) > 1:
        best, best_pair = -1.0, None
        for i, j in combinations(range(len(clusters)), 2):
            if blocked(clusters[i], clusters[j]):
                continue
            avg = sum(s(a, b) for a in clusters[i] for b in clusters[j]) / (
                len(clusters[i]) * len(clusters[j])
            )
            if avg > best:
                best, best_pair = avg, (i, j)
        if best_pair is None or best < threshold:
            break
        i, j = best_pair
        clusters[i] = clusters[i] + clusters[j]
        del clusters[j]
    return [sorted(c) for c in clusters]


def cluster_records(
    n: int,
    match_edges: list[tuple[int, int]],
    sim: SimFn,
    cohesion_threshold: float = 0.5,
    merge_threshold: float = 0.5,
    must_link: set[frozenset[int]] | None = None,
    cannot_link: set[frozenset[int]] | None = None,
    max_split_size: int = 80,
) -> list[tuple[list[int], float, bool]]:
    """Return (members, cohesion, was_split) per cluster."""
    must_link = must_link or set()
    cannot_link = cannot_link or set()
    edges = [e for e in match_edges if frozenset(e) not in cannot_link]
    edges += [tuple(p) for p in must_link]  # type: ignore[misc]
    out: list[tuple[list[int], float, bool]] = []
    for comp in connected_components(n, edges):
        if len(comp) < 3 and not any(frozenset(p) in cannot_link for p in combinations(comp, 2)):
            out.append((comp, cohesion(comp, sim), False))
            continue
        if len(comp) > max_split_size:  # too big to score all pairs; keep but flag low cohesion
            out.append((comp, 0.0, False))
            continue
        coh = cohesion(comp, sim)
        violates = any(frozenset(p) in cannot_link for p in combinations(comp, 2))
        if coh >= cohesion_threshold and not violates:
            out.append((comp, coh, False))
            continue
        for part in average_linkage(comp, sim, merge_threshold, must_link, cannot_link):
            out.append((part, cohesion(part, sim), True))
    return out
