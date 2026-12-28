"""The rules of feed.gpu.estimator in plain Python, with exact integers for costs and sums."""

from __future__ import annotations

import math

import numpy as np

UNIT = 1 << 20
INFINITE = 1 << 60


class EstimatorModel:
    def __init__(self, arrays, config) -> None:
        a, self.c = arrays, config
        lines = lambda offsets, items: [items[i:j].tolist() for i, j in zip(offsets[:-1], offsets[1:], strict=True)]  # noqa: E731
        self.checks = lines(a.column_offsets, a.column_checks)
        self.moves = lines(a.move_offsets, a.move_columns)
        self.column_moves = lines(a.column_move_offsets, a.column_moves)
        self.cost, self.label = a.cost.tolist(), a.label.tolist()

    def total(self, word) -> int:
        return sum(self.cost[c] for c in word)

    def class_of(self, word) -> int:
        label = 0
        for c in word:
            label ^= self.label[c]
        return label

    def gain(self, word, move) -> int:
        return sum(self.cost[c] if c in word else -self.cost[c] for c in self.moves[move])

    def lower(self, word: frozenset) -> frozenset:
        while True:
            touching = {m for c in word for m in self.column_moves[c]}
            gain, move = max(((self.gain(word, m), -m) for m in touching), default=(0, 0))
            if gain <= 0:
                return word
            word = word ^ frozenset(self.moves[-move])

    def child(self, u: frozenset, v: frozenset) -> frozenset | None:
        left, taken, fragments = set(u ^ v), set(), 0
        at_check: dict[int, list[int]] = {}
        for c in left:
            for d in self.checks[c]:
                at_check.setdefault(d, []).append(c)
        while left:
            fragments += 1
            queue = [left.pop()]
            for c in queue:
                for d in self.checks[c]:
                    for other in at_check[d]:
                        if other in left:
                            left.remove(other)
                            queue.append(other)
            if sum(self.cost[c] if c in u else -self.cost[c] for c in queue) > 0:
                taken.update(queue)
        return u ^ frozenset(taken) if taken and taken != set(u ^ v) else None

    def recombine(self, pool: list) -> list:
        """pool: (cost, slot, word), sorted. Python's sort is stable."""
        lowered: dict[frozenset, frozenset] = {}
        for _ in range(self.c.recombination_passes):
            parents, classes = [], set()
            for i, entry in enumerate(pool):
                label = self.class_of(entry[2])
                most = max(2, self.c.recombination_parents)
                if self.c.recombination_classes is not None and len(parents) == most + self.c.recombination_classes:
                    break
                if i < most or label not in classes:
                    parents.append(entry)
                classes.add(label)
            known, children = {entry[2] for entry in pool}, []
            for i, (_, slot_u, u) in enumerate(parents):
                for _, slot_v, v in parents[i + 1 :]:
                    raw = self.child(u, v)
                    if raw is None:
                        continue
                    if raw not in lowered:
                        lowered[raw] = self.lower(raw)
                    word = lowered[raw]
                    if word not in known:
                        known.add(word)
                        children.append((self.total(word), min(slot_u, slot_v), word))
            if not children:
                break
            pool = sorted(pool + children, key=lambda e: e[:2])
        return pool

    def explore(self, seeds: list, expansions: int, limit: int) -> dict:
        """seeds: (cost, word) of a class. The search from the start; continuing gives the same."""
        order = [sorted(word) for _, word in seeds]  # columns of each state, None until needed
        cost, visited = [c for c, _ in seeds], {word for _, word in seeds}
        origin = [None] * len(seeds)
        opened, minimum, best, done = set(range(len(seeds))), cost[0], 0, 0
        expand, collect = (round(w * UNIT) for w in (self.c.valley_expand_window, self.c.valley_collect_window))
        while done < expansions and len(cost) < limit and opened:
            state = min(opened, key=lambda i: (cost[i], i))
            if cost[state] > minimum + expand:
                break
            opened.remove(state)
            done += 1
            if order[state] is None:
                before, move = origin[state]
                columns = self.moves[move]
                order[state] = [c for c in order[before] if c not in columns] + [
                    c for c in columns if c not in order[before]]
            word, highest, lowest = frozenset(order[state]), minimum + collect, None
            count = len(cost)
            for column in order[state]:
                for move in self.column_moves[column]:
                    if next(c for c in self.moves[move] if c in word) != column:
                        continue
                    new = cost[state] - self.gain(word, move)
                    if new > highest or (next_word := word ^ frozenset(self.moves[move])) in visited:
                        continue
                    if new < minimum and (lowest is None or new < lowest[0]):
                        lowest = new, count, next_word
                    count += 1
                    if len(cost) < limit:
                        visited.add(next_word)
                        opened.add(len(cost))
                        cost.append(new)
                        order.append(None)
                        origin.append((state, move))
            if lowest is not None:
                new, best, next_word = lowest
                word = self.lower(next_word)
                if word not in visited:
                    visited.add(word)
                    best = len(cost)
                    opened.add(best)
                    cost.append(self.total(word))
                    order.append(sorted(word))
                    origin.append(None)
                minimum = cost[best]
        z = sum(round(math.exp(-(c - minimum) / UNIT) * 2**40) for c in cost if c <= minimum + collect)
        if order[best] is None:
            before, move = origin[best]
            order[best] = set(order[before]) ^ set(self.moves[move])
        return {"minimum": minimum, "size": len(cost), "expanded": done, "word": frozenset(order[best]),
                "score": math.log(z / 2**40) - minimum / UNIT}

    def valleys(self, pool: list) -> tuple[frozenset, list]:
        c, groups = self.c, {}
        for cost, slot, word in pool:
            groups.setdefault(self.class_of(word), []).append((cost, slot, word))
        cutoff = pool[0][0] + round(min(c.valley_cutoff, 1e9) * UNIT)
        groups = {label: g for label, g in groups.items() if g[0][0] <= cutoff}
        if len(groups) < 2 or not self.moves:
            return pool[0][2], []
        seeds = [[(e[0], e[2]) for e in g[: c.valley_max_seeds]] for g in groups.values()]
        slots = [min(e[1] for e in g) for g in groups.values()]
        budget, limit = c.valley_max_expansions, c.valley_max_states
        ranking = lambda: sorted(range(len(seeds)), key=lambda i: (-found[i]["score"], slots[i], i))  # noqa: E731
        if not c.adaptive_valleys:
            found = [self.explore(s, budget, limit) for s in seeds]
        else:
            found = [self.explore(s, 24, limit) for s in seeds]
            initial = ranking()[0]
            cutoff = found[initial]["score"] - c.adaptive_gap
            for i, s in enumerate(seeds):
                if found[i]["score"] >= cutoff:
                    found[i] = self.explore(s, budget, limit)
            a, b, *_ = ranking()
            if initial != a or found[a]["score"] - found[b]["score"] < 1.5:
                for i in (a, b):
                    found[i] = self.explore(seeds[i], 2 * budget, 2 * limit)
        return found[ranking()[0]]["word"], [(label, f) for label, f in zip(groups, found, strict=True)]

    def decide(self, words: list[np.ndarray]) -> tuple[frozenset, bool, list, list]:
        """best word, explored, pool, explored classes, from words that are local minima."""
        pool, known, c = [], set(), self.c
        for slot, word in enumerate(frozenset(w.tolist()) for w in words):
            if word not in known:
                known.add(word)
                pool.append((self.total(word), slot, word))
        pool.sort(key=lambda e: e[:2])
        if len(pool) == 1:
            return pool[0][2], False, pool, []
        if c.margin_gate > 0:
            lead = self.class_of(pool[0][2])
            second = next((e[0] for e in pool if self.class_of(e[2]) != lead), None)
            if (pool[0][0] / UNIT < c.lone_class_energy_limit if second is None
                    else (second - pool[0][0]) / UNIT > c.margin_gate):
                return pool[0][2], False, pool, []
        pool = self.recombine(pool)
        word, classes = self.valleys(pool)
        return word, True, pool, classes
