import os

# Translate maze bytes to cell codes: wall/newline -> 0, open -> 1,
# S -> 2 (forward-visited), E -> 3 (backward-visited / A* target).
_TABLE = bytes(
    1 if c == 46 else 2 if c == 83 else 3 if c == 69 else 0 for c in range(256)
)


def _grid(chunk, stride):
    # Pad with a zero row top and bottom so up/down moves off the grid
    # land on 0; left/right moves off a row land on the newline (0).
    grid = bytearray(stride)
    grid += chunk.translate(_TABLE)
    grid += bytes(stride)
    return grid


def _bidir(chunk, stride, s, e):
    """Bidirectional BFS, expanding the smaller frontier one level at a time."""
    grid = _grid(chunk, stride)
    front = [s + stride]
    back = [e + stride]
    own, other = 2, 3
    d_front = d_back = 0
    while front and back:
        if len(front) > len(back):
            front, back = back, front
            own, other = other, own
            d_front, d_back = d_back, d_front
        d_front += 1
        nxt = []
        append = nxt.append
        for p in front:
            n = p - 1
            v = grid[n]
            if v == 1:
                grid[n] = own
                append(n)
            elif v == other:
                return d_front + d_back
            n = p + 1
            v = grid[n]
            if v == 1:
                grid[n] = own
                append(n)
            elif v == other:
                return d_front + d_back
            n = p - stride
            v = grid[n]
            if v == 1:
                grid[n] = own
                append(n)
            elif v == other:
                return d_front + d_back
            n = p + stride
            v = grid[n]
            if v == 1:
                grid[n] = own
                append(n)
            elif v == other:
                return d_front + d_back
        front = nxt
    return -1


def _astar(chunk, stride, s, e, sr, sc, er, ec, manhattan, cap):
    """A* with Manhattan heuristic and bucket queue (f = g + h).

    Neighbour f is either the current bucket's f (step toward E) or f + 2
    (step away), so buckets are indexed by (f - manhattan) // 2.  Within a
    bucket, LIFO order dives along equal-f plateaus toward E.  Returns None
    if expansions exceed cap or the forced detour grows large, so the caller
    can fall back to bidirectional BFS on mazes where A* would flounder
    (long detours, no path, enclosed exit).
    """
    grid = _grid(chunk, stride)
    target = e + stride
    g = [-1] * len(grid)
    g[s + stride] = 0
    # Packed entry: position | h | row | col (row/col < 2048, h < 4096).
    buckets = [[((s + stride) << 34) | (manhattan << 22) | (sr << 11) | sc]]
    bi = 0
    last = 0
    expansions = 0
    while bi <= last:
        if bi + 1 == len(buckets):
            buckets.append([])
        bucket = buckets[bi]
        next_bucket = buckets[bi + 1]
        f_limit = manhattan + 2 * bi
        while bucket:
            entry = bucket.pop()
            p = entry >> 34
            if grid[p] == 0:  # already closed
                continue
            gp = g[p]
            h = (entry >> 22) & 4095
            if gp + h > f_limit:  # stale entry, superseded by a shorter g
                continue
            if p == target:
                return gp
            grid[p] = 0
            ng = gp + 1
            expansions += 1
            if expansions > cap:
                return None
            r = (entry >> 11) & 2047
            c = entry & 2047
            n = p - 1
            v = grid[n]
            if v == 1 or v == 3:
                gn = g[n]
                if gn < 0 or ng < gn:
                    g[n] = ng
                    if c > ec:
                        bucket.append((n << 34) | ((h - 1) << 22) | (r << 11) | (c - 1))
                    else:
                        next_bucket.append((n << 34) | ((h + 1) << 22) | (r << 11) | (c - 1))
            n = p + 1
            v = grid[n]
            if v == 1 or v == 3:
                gn = g[n]
                if gn < 0 or ng < gn:
                    g[n] = ng
                    if c < ec:
                        bucket.append((n << 34) | ((h - 1) << 22) | (r << 11) | (c + 1))
                    else:
                        next_bucket.append((n << 34) | ((h + 1) << 22) | (r << 11) | (c + 1))
            n = p - stride
            v = grid[n]
            if v == 1 or v == 3:
                gn = g[n]
                if gn < 0 or ng < gn:
                    g[n] = ng
                    if r > er:
                        bucket.append((n << 34) | ((h - 1) << 22) | ((r - 1) << 11) | c)
                    else:
                        next_bucket.append((n << 34) | ((h + 1) << 22) | ((r - 1) << 11) | c)
            n = p + stride
            v = grid[n]
            if v == 1 or v == 3:
                gn = g[n]
                if gn < 0 or ng < gn:
                    g[n] = ng
                    if r < er:
                        bucket.append((n << 34) | ((h - 1) << 22) | ((r + 1) << 11) | c)
                    else:
                        next_bucket.append((n << 34) | ((h + 1) << 22) | ((r + 1) << 11) | c)
        if next_bucket and bi == last:
            last = bi + 1
        bi += 1
        if bi > 20 and expansions > 10000:
            return None
    return -1


def _solve(chunk):
    nl = chunk.find(b"\n")
    cols = nl if nl >= 0 else len(chunk)
    stride = cols + 1
    rows = (len(chunk) + 1) // stride
    s = chunk.find(b"S")
    e = chunk.find(b"E")
    sr, sc = divmod(s, stride)
    er, ec = divmod(e, stride)
    manhattan = abs(sr - er) + abs(sc - ec)
    if manhattan == 1:
        return 1
    walls = chunk.count(b"#")
    if walls == 0:
        return manhattan
    cells = rows * cols
    # A* wins big when the shortest path is near-Manhattan (open, lattice,
    # random-wall and looped mazes); bidirectional BFS wins on perfect
    # mazes, serpentines and dense/no-path mazes.  Wall density separates
    # most of these, and the expansion cap bounds the rest.
    if (
        cells >= 8000
        and manhattan >= 50
        and cols <= 2047
        and rows <= 2047
        and walls * 100 <= 38 * cells
    ):
        ans = _astar(
            chunk, stride, s, e, sr, sc, er, ec, manhattan, cells // 10 + 2000
        )
        if ans is not None:
            return ans
    return _bidir(chunk, stride, s, e)


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = os.listdir(in_dir)[0]
    with open(os.path.join(in_dir, name), "rb") as fh:
        data = fh.read()
    answers = [_solve(chunk) for chunk in data.split(b"\n\n") if chunk]
    out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
    with open(os.path.join(out_dir, out_name), "w") as fh:
        fh.write("\n".join(map(str, answers)))
        fh.write("\n")


main()
