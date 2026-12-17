"""Exact shortest paths in several grid mazes, fast.

Bidirectional level BFS from S and E over a wall-padded grid, always
expanding the smaller frontier.  One signed distance list encodes
everything: 0 = unvisited open cell, 1 = wall, d + 2 = reached from S
in d steps, -(d + 2) = reached from E in d steps.  The padding ring of
walls removes every bounds check and makes row wrap impossible.

Meeting candidates are recorded whenever an expansion step touches a
cell already reached from the other side, and the search stops only
once ds + de + 1 >= best (ds/de = depths of the two live frontiers):
any still-undiscovered S-E path would then be at least ds + de + 1
long, so the recorded best is provably the shortest path length.
While a frontier stays tiny (corridors), one call expands many levels,
which keeps the balance without paying a call per step.

A maze with no walls at all is answered by Manhattan distance.  A
large maze with very few walls (<= 2.5%) is solved by A* with the
Manhattan heuristic instead, which walks almost straight to E; if A*
expands suspiciously many cells (a sparse wall barrier forcing a long
detour or no path), it gives up and the bidirectional BFS takes over,
so the worst case stays bounded.
"""

_TABLE = bytes(1 if i == 35 else 0 for i in range(256))  # '#' -> 1, else 0
_INF = 1000000000


def _expand_fwd(frontier, dist, pw, nd, best, other):
    levels = 0
    while frontier:
        nd += 1
        code = nd + 2
        new = []
        append = new.append
        for u in frontier:
            v = u - 1
            dv = dist[v]
            if dv == 0:
                dist[v] = code
                append(v)
            elif dv < 0:
                cand = nd - dv - 2
                if cand < best:
                    best = cand
            v = u + 1
            dv = dist[v]
            if dv == 0:
                dist[v] = code
                append(v)
            elif dv < 0:
                cand = nd - dv - 2
                if cand < best:
                    best = cand
            v = u - pw
            dv = dist[v]
            if dv == 0:
                dist[v] = code
                append(v)
            elif dv < 0:
                cand = nd - dv - 2
                if cand < best:
                    best = cand
            v = u + pw
            dv = dist[v]
            if dv == 0:
                dist[v] = code
                append(v)
            elif dv < 0:
                cand = nd - dv - 2
                if cand < best:
                    best = cand
        frontier = new
        levels += 1
        if levels >= 64 or len(frontier) > 8 or nd + other + 1 >= best:
            break
    return frontier, nd, best


def _expand_bwd(frontier, dist, pw, nd, best, other):
    levels = 0
    while frontier:
        nd += 1
        code = -(nd + 2)
        new = []
        append = new.append
        for u in frontier:
            v = u - 1
            dv = dist[v]
            if dv == 0:
                dist[v] = code
                append(v)
            elif dv > 1:
                cand = nd + dv - 2
                if cand < best:
                    best = cand
            v = u + 1
            dv = dist[v]
            if dv == 0:
                dist[v] = code
                append(v)
            elif dv > 1:
                cand = nd + dv - 2
                if cand < best:
                    best = cand
            v = u - pw
            dv = dist[v]
            if dv == 0:
                dist[v] = code
                append(v)
            elif dv > 1:
                cand = nd + dv - 2
                if cand < best:
                    best = cand
            v = u + pw
            dv = dist[v]
            if dv == 0:
                dist[v] = code
                append(v)
            elif dv > 1:
                cand = nd + dv - 2
                if cand < best:
                    best = cand
        frontier = new
        levels += 1
        if levels >= 64 or len(frontier) > 8 or nd + other + 1 >= best:
            break
    return frontier, nd, best


def _astar(grid, pw, sx, sy, ex, ey, cells):
    """A* with Manhattan heuristic; None means 'give up, use BFS'."""
    from heapq import heappop, heappush

    gscore = [-1] * len(grid)
    s = (sy + 1) * pw + sx + 1
    e = (ey + 1) * pw + ex + 1
    gscore[s] = 0
    dx = sx - ex
    dy = sy - ey
    heap = [(abs(dx) + abs(dy), 0, s, dx, dy)]
    cap = 10000 + cells // 48
    expansions = 0
    while heap:
        f, negg, u, dx, dy = heappop(heap)
        g = -negg
        if u == e:
            return g
        if g != gscore[u]:
            continue
        expansions += 1
        if expansions > cap:
            return None
        ng = g + 1
        h = f - g
        v = u - 1
        if not grid[v]:
            gv = gscore[v]
            if gv < 0 or ng < gv:
                gscore[v] = ng
                nh = h - 1 if dx > 0 else h + 1
                heappush(heap, (ng + nh, -ng, v, dx - 1, dy))
        v = u + 1
        if not grid[v]:
            gv = gscore[v]
            if gv < 0 or ng < gv:
                gscore[v] = ng
                nh = h - 1 if dx < 0 else h + 1
                heappush(heap, (ng + nh, -ng, v, dx + 1, dy))
        v = u - pw
        if not grid[v]:
            gv = gscore[v]
            if gv < 0 or ng < gv:
                gscore[v] = ng
                nh = h - 1 if dy > 0 else h + 1
                heappush(heap, (ng + nh, -ng, v, dx, dy - 1))
        v = u + pw
        if not grid[v]:
            gv = gscore[v]
            if gv < 0 or ng < gv:
                gscore[v] = ng
                nh = h - 1 if dy < 0 else h + 1
                heappush(heap, (ng + nh, -ng, v, dx, dy + 1))
    return -1


def _solve_maze(rows):
    h = len(rows)
    w = len(rows[0])
    sx = sy = ex = ey = -1
    walls = 0
    for y, row in enumerate(rows):
        walls += row.count(b"#")
        if sx < 0:
            x = row.find(b"S")
            if x >= 0:
                sx, sy = x, y
        if ex < 0:
            x = row.find(b"E")
            if x >= 0:
                ex, ey = x, y
    if walls == 0:
        return abs(sx - ex) + abs(sy - ey)

    pw = w + 2
    grid = bytearray(b"\x01") * (pw * (h + 2))
    table = _TABLE
    for y, row in enumerate(rows):
        base = (y + 1) * pw + 1
        grid[base:base + w] = row.translate(table)
    cells = w * h
    if cells > 4000 and walls * 40 <= cells:
        ans = _astar(grid, pw, sx, sy, ex, ey, cells)
        if ans is not None:
            return ans
    dist = list(grid)
    del grid

    s = (sy + 1) * pw + sx + 1
    e = (ey + 1) * pw + ex + 1
    dist[s] = 2
    dist[e] = -2
    fs = [s]
    fe = [e]
    ds = de = 0
    best = _INF
    expand_fwd = _expand_fwd
    expand_bwd = _expand_bwd
    while fs and fe:
        if ds + de + 1 >= best:
            break
        if len(fs) <= len(fe):
            fs, ds, best = expand_fwd(fs, dist, pw, ds, best, de)
        else:
            fe, de, best = expand_bwd(fe, dist, pw, de, best, ds)
    return best if best < _INF else -1


def solve(data):
    answers = []
    rows = []
    for line in data.splitlines():
        if line:
            rows.append(line)
        elif rows:
            answers.append(str(_solve_maze(rows)))
            rows = []
    if rows:
        answers.append(str(_solve_maze(rows)))
    return "\n".join(answers) + "\n" if answers else ""


def main():
    import os

    names = os.listdir("/input")
    name = names[0]
    for candidate in names:
        if candidate.endswith(".in"):
            name = candidate
            break
    ident = name[:-3] if name.endswith(".in") else name
    with open("/input/" + name, "rb") as fh:
        data = fh.read()
    out = solve(data)
    os.makedirs("/output", exist_ok=True)
    with open("/output/" + ident + ".out", "w") as fh:
        fh.write(out)


if __name__ == "__main__":
    main()
