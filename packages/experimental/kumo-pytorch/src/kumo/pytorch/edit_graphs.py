# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Graph neighborhoods of `Task.perturb` variants, rebuilt from each variant's rows.

A variant's neighborhood is sampled as the task's engine samples it:

- `MemoryGraphs` runs the in-memory engine's sampler over each variant's rows,
  for `InMemoryEngine` tasks and `ServingAssembler.perturb`.
- `NativeGraphs` replays DiskGraph's native walk in Python, for
  `DiskGraphEngine` tasks: frontier nodes in node-type then storage order,
  each node's neighbors in adjacency order (newest first, equal times in the
  index's own order), first sight assigns a node's index, and a node already
  in the sample is not expanded again. Storage order is the stored row order;
  an inserted row, even one replacing a deleted row of the same key, comes
  after every stored row. Refused, as an index built from the edited data
  could order them differently: keeping a neighbor whose equally timed
  neighbors include a row an edit inserted, relinked or moved in time, and a
  uniform hop with more neighbors than its fanout after an edit that inserts,
  deletes or relinks a graph row or changes its time, since native uniform
  draws depend on the index layout.

Every variant's uniform draws use the anchor's own sample ID and the call's
seed, so variants differ only by their edits.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import torch

from kumo.pytorch.contract.sample import GraphLayer, GraphSample, NeighborhoodSpec, SampleSpec
from kumo.pytorch.contract.schema import DataSchema, table_clock
from kumo.pytorch.data.records import cutoff_to_epoch, timestamp_to_epoch
from kumo.pytorch.engine import GraphRoot
from kumo.pytorch.engines.in_memory.graph import InMemoryGraphSampler

# A fanout no neighbor list reaches: the walk keeps every candidate.
_EVERY = 1 << 30


def _traversals(sample: SampleSpec) -> Iterable[GraphSample]:
    for neighborhood in sample.neighborhoods.values():
        for layer in neighborhood.layers:
            yield from layer.samples


def graph_tables(schema: DataSchema, sample: SampleSpec) -> set[str]:
    """The tables the sample's graph neighborhoods walk."""

    relations = {relation.name: relation for relation in schema.relations}
    tables = {sample.entity.table}
    for traversal in _traversals(sample):
        relation = relations[traversal.relation]
        tables |= {relation.left_table, relation.right_table}
    return tables


def linked_rows(
    schema: DataSchema, sample: SampleSpec, edits: Iterable[Any]
) -> set[tuple[str, Any]]:
    """Rows an edit points a graph relation at: ``(table, primary key)`` pairs.

    A `SetCell` or `InsertRow` that sets a relation column to a key of the
    other side's primary key links its row to that row.
    """

    from kumo.pytorch.edits import InsertRow, SetCell

    walked = {traversal.relation for traversal in _traversals(sample)}
    tables = {table.name: table for table in schema.tables}
    sides = []
    for relation in schema.relations:
        if relation.name not in walked:
            continue
        for here, column, there, key in (
            (relation.left_table, relation.left_key, relation.right_table, relation.right_key),
            (relation.right_table, relation.right_key, relation.left_table, relation.left_key),
        ):
            if tables[there].primary_key == key:
                sides.append((here, column, there))
    linked = set()
    for edit in edits:
        if isinstance(edit, SetCell):
            values = {edit.column: edit.value}
        elif isinstance(edit, InsertRow):
            values = edit.row
        else:
            continue
        for here, column, there in sides:
            if edit.table == here and values.get(column) is not None:
                linked.add((there, values[column]))
    return linked


def is_native(source: Any) -> bool:
    """Whether ``source`` samples graphs natively (DiskGraph), without importing it."""

    return hasattr(source, "_sampling_plan") and hasattr(source, "_relation_mapping")


# -- every row a variant's neighborhood may reach -----------------------------------


def reach(
    source: Any, schema: DataSchema, sample: SampleSpec, request: Any, linked: set[tuple[str, Any]]
) -> tuple[dict[str, list[Any]], NativeLayout | None]:
    """Identities of the rows each hop may visit, per table, and their DiskGraph layout.

    Every candidate of every traversal is followed, from the anchor and from
    each row in ``linked`` at every hop, so deleting a row lets the next one
    in, and an edited relation column reaches what the new key reaches.
    Recent hops stop at the as-of time; uniform hops read at any time.
    """

    if is_native(source):
        return _native_reach(source, schema, sample, request, linked)
    return _memory_reach(source._graph, sample, request, linked), None


def _memory_reach(
    graph: InMemoryGraphSampler, sample: SampleSpec, request: Any, linked: set[tuple[str, Any]]
) -> dict[str, list[Any]]:
    root = GraphRoot(request.sample_id, request.entity_id, cutoff_to_epoch(request.as_of_time))
    extra = []
    for table, key in sorted(linked, key=repr):
        rows = graph._index(table, graph._table_specs[table].primary_key).get(key, ())
        extra.extend((table, row) for row in rows)
    found: dict[str, dict[Any, None]] = defaultdict(dict)
    for neighborhood in sample.neighborhoods.values():
        entity = graph._row(sample.entity.table, request.entity_id)
        frontier = {(sample.entity.table, id(entity)): (sample.entity.table, entity)}
        for layer in neighborhood.layers:
            frontier.update({(table, id(row)): (table, row) for table, row in extra})
            reached = {}
            for traversal in layer.samples:
                wide = replace(traversal, fanout=_EVERY)
                for table, row in frontier.values():
                    target, rows = graph._neighbors(row, table, wide, root, 0, 0)
                    for item in rows:
                        reached[(target, id(item))] = (target, item)
                        found[target][graph._identity(target, item)] = None
            frontier = reached
    for table, row in extra:
        found[table][graph._identity(table, row)] = None
    return {table: list(keys) for table, keys in found.items()}


@dataclass(frozen=True)
class NativeLayout:
    """Where the stored rows a variant may reach sit in a DiskGraph index.

    :param node_ids: node ID (storage order) per table and row identity.
    :param ranks: per (relation key, row identity), the row's position in its
        source node's native adjacency list, which orders rows of equal time.
    """

    node_ids: Mapping[str, Mapping[Any, int]]
    ranks: Mapping[tuple[str, Any], int]


def _native_reach(
    source: Any, schema: DataSchema, sample: SampleSpec, request: Any, linked: set[tuple[str, Any]]
) -> tuple[dict[str, list[Any]], NativeLayout]:
    import pyarrow as pa

    tables = {table.name: table for table in schema.tables}
    cutoff = source._cutoff(request.as_of_time)
    unit = getattr(source._diskgraph.TimeUnit, source._clock.capitalize())
    (root,) = source._root_ids(sample.entity.table, [request])
    extra: dict[str, set[int]] = defaultdict(set)
    for table, key in linked:
        dtype = tables[table].columns[tables[table].primary_key]
        (node,) = source._sampler.lookup_node_ids(table, pa.array([key], dtype.to_arrow()))
        if node is not None:
            extra[table].add(int(node))
    found: dict[str, set[int]] = defaultdict(set)
    found[sample.entity.table].add(root)
    ranks: dict[tuple[str, str, int], int] = {}
    positions: dict[tuple[str, int], int] = {}
    for table, nodes in extra.items():
        found[table] |= nodes
    for neighborhood in sample.neighborhoods.values():
        frontier: dict[str, set[int]] = defaultdict(set, {sample.entity.table: {root}})
        for layer in neighborhood.layers:
            for table, nodes in extra.items():
                frontier[table] |= nodes
            wide = NeighborhoodSpec(
                (GraphLayer(tuple(replace(item, fanout=_EVERY) for item in layer.samples)),)
            )
            plan, _physical = source._sampling_plan(wide)
            roots = {table: sorted(nodes) for table, nodes in frontier.items() if nodes}
            events = list(
                source._sampler.sample(
                    roots,
                    plan,
                    fused=False,
                    seed_timestamps={
                        table: [cutoff] * len(nodes) for table, nodes in roots.items()
                    },
                    swap_edge_direction=False,
                    seed_timestamp_unit=unit,
                )
            )
            nodes_by_type: dict[str, list[int]] = defaultdict(list)
            for event in events:
                if event["type"] == "node":
                    table = source._node_types[event["type_id"]]
                    nodes_by_type[table].extend(source._column(event["batch"], "id_b"))
            frontier = defaultdict(set)
            for event in events:
                if event["type"] != "edge":
                    continue
                relation = source._relations_by_id[event["rel_id"]]
                name, here, there = relation["name"], relation["src_type"], relation["dst_type"]
                batch = event["batch"]
                for left, right in zip(
                    source._column(batch, "id_a"), source._column(batch, "id_b"), strict=True
                ):
                    node = nodes_by_type[there][right]
                    frontier[there].add(node)
                    # Each root's neighbors arrive in its adjacency order.
                    parent = (name, nodes_by_type[here][left])
                    ranks.setdefault((name, there, node), positions.get(parent, 0))
                    positions[parent] = positions.get(parent, 0) + 1
            for table, nodes in frontier.items():
                found[table] |= nodes
    identities: dict[str, list[Any]] = {}
    node_ids: dict[str, dict[Any, int]] = {}
    for table, nodes in found.items():
        ordered = sorted(nodes)
        key = tables[table].primary_key
        if key is None:
            keys = ordered
        else:
            keys = source._feature_arrays(table, ordered, (key,))[key].to_pylist()
        identities[table] = keys
        node_ids[table] = dict(zip(keys, ordered, strict=True))
    identity = {
        table: {node: key for key, node in nodes.items()} for table, nodes in node_ids.items()
    }
    ranked = {(name, identity[table][node]): rank for (name, table, node), rank in ranks.items()}
    return identities, NativeLayout(node_ids, ranked)


# -- in-memory engine semantics ----------------------------------------------------------


class _RowsGraph(InMemoryGraphSampler):
    """The in-memory sampler reading one variant's rows through its sample builder's indexes."""

    def __init__(self, owner: MemoryGraphs, builder: Any):
        self._table_specs = owner.table_specs
        self._relations = owner.relations
        self._ordinals = owner.ordinals
        self._builder = builder
        self._owner = owner
        self._views: dict[tuple[str, str], _Values] = {}

    def _neighbors(self, row, current_table, traversal, root, seed, epoch):
        relation = self._relations[traversal.relation]
        if traversal.direction == "forward":
            source_key, target, target_key = (
                relation.left_key,
                relation.right_table,
                relation.right_key,
            )
        else:
            source_key, target, target_key = (
                relation.right_key,
                relation.left_table,
                relation.left_key,
            )
        entry = self._builder._index(target, target_key).get(row.get(source_key))
        if entry is None:
            return super()._neighbors(row, current_table, traversal, root, seed, epoch)
        # An index entry no edit touched is the same object in every variant, so is its draw.
        key = (id(entry), current_table, traversal, root, seed, epoch)
        known = self._owner.neighbors.get(key)
        if known is None or known[0] is not entry:
            result = super()._neighbors(row, current_table, traversal, root, seed, epoch)
            known = self._owner.neighbors[key] = (entry, result)
        return known[1]

    def _index(self, table: str, column: str) -> Any:
        view = self._views.get((table, column))
        if view is None:
            keyless = self._table_specs[table].primary_key is None
            view = self._views[(table, column)] = _Values(
                self._builder._index(table, column), self._ordinals[table] if keyless else None
            )
        return view


class _Values:
    """A sample builder's index, giving each row's values as the graph sampler reads them."""

    def __init__(self, index: Any, ordinals: dict[int, int] | None):
        self._index = index
        self._ordinals = ordinals

    def get(self, value: Any, default: Any = ()) -> Any:
        rows = self._index.get(value)
        if not rows:
            return default
        if self._ordinals is not None:
            self._ordinals.update((id(row.values), row.ordinal) for row in rows)
        return tuple(row.values for row in rows)


class MemoryGraphs:
    """Variant neighborhoods as the in-memory engine samples them."""

    def __init__(self, schema: DataSchema):
        self.table_specs = {table.name: table for table in schema.tables}
        self.relations = {relation.name: relation for relation in schema.relations}
        # Keyless rows' IDs, by the identity of their values: the sampler's own convention.
        self.ordinals: dict[str, dict[int, int]] = defaultdict(dict)
        self.neighbors: dict[tuple, tuple[Any, Any]] = {}

    def sample(
        self,
        sample: SampleSpec,
        spec: Any,
        state: Any,
        roots: Sequence[tuple[GraphRoot, Any]],
        seed: int,
        epoch: int,
    ) -> tuple[dict[str, Any], list[Any]]:
        """One batch's graph, each root sampled from its own builder's rows, in order.

        Also returns each sample's nodes and edges, to compare variants.
        """

        if getattr(spec, "topology", "relations") == "sampled":
            raise ValueError("sampled graph topology requires native DiskGraph AnchorTable batches")
        neighborhood = sample.neighborhoods[spec.source]
        node_rows: dict[str, list[Any]] = defaultdict(list)
        owners: dict[str, list[int]] = defaultdict(list)
        edges: dict[str, list[tuple[int, int]]] = defaultdict(list)
        signatures = []
        graph = None
        for owner, (root, builder) in enumerate(roots):
            graph = _RowsGraph(self, builder)
            rows, _owners, pairs = graph._collect(
                sample.entity.table, neighborhood, [root], seed, epoch
            )
            offsets = {table: len(node_rows[table]) for table in rows}
            for table, items in rows.items():
                node_rows[table].extend(items)
                owners[table].extend([owner] * len(items))
            for relation, items in pairs.items():
                kind = self.relations[relation]
                left, right = offsets.get(kind.left_table, 0), offsets.get(kind.right_table, 0)
                edges[relation].extend((a + left, b + right) for a, b in items)
            signatures.append(
                (
                    {
                        table: [(graph._identity(table, row), row) for row in items]
                        for table, items in rows.items()
                    },
                    dict(pairs),
                )
            )
        assert graph is not None
        output = {
            "nodes": graph._node_output(
                sample.entity.table, neighborhood, spec, state, node_rows, owners
            ),
            "edges": graph._edge_output(neighborhood, edges),
        }
        return output, signatures


# -- DiskGraph semantics ------------------------------------------------------------


@dataclass
class _Walk:
    """One sample's native walk: nodes per table in index order, edges per relation key."""

    nodes: dict[str, list[tuple[int, Any, Any]]]  # table -> (hop, identity, values)
    edges: dict[str, list[tuple[int, int, int]]]  # physical relation -> (hop, source, target)


class NativeGraphs:
    """Variant neighborhoods as DiskGraph samples them, replayed over each variant's rows.

    :param source: the task's DiskGraph source, for its node types and relation layout.
    :param layout: where the stored rows sit in the index.
    :param picks: per (relation key, source identity), the neighbors native
        uniform sampling drew for the unedited sample, in order.
    """

    def __init__(
        self,
        source: Any,
        schema: DataSchema,
        sample: SampleSpec,
        layout: NativeLayout,
        picks: Mapping[tuple[str, Any], Sequence[Any]],
    ):
        from kumo.pytorch.engines import diskgraph

        self._native = diskgraph
        self._tables = {table.name: table for table in schema.tables}
        self._relations = {relation.name: relation for relation in schema.relations}
        self._mapping = source._relation_mapping
        self._type_order = {name: index for index, name in enumerate(source._node_types)}
        self._relation_order = {
            item["name"]: index for index, item in enumerate(source._relations_by_id)
        }
        self._relation_source = {item["name"]: item["src_type"] for item in source._relations_by_id}
        self._node_ids = layout.node_ids
        self._ranks = layout.ranks
        self._picks = picks
        self._sample = sample
        self._sorted: dict[tuple[int, str], tuple[Any, list[tuple]]] = {}
        self._stored: dict[str, dict[Any, Any]] = {}
        self._reshaped: dict[int, tuple[Any, bool]] = {}
        # The columns that place a row in the graph: its clock and relation keys.
        self._structure: dict[str, set[str]] = defaultdict(set)
        for traversal in _traversals(sample):
            relation = self._relations[traversal.relation]
            self._structure[relation.left_table].add(relation.left_key)
            self._structure[relation.right_table].add(relation.right_key)
        for table in list(self._structure):
            clock = table_clock(self._tables[table])
            if clock is not None:
                self._structure[table].add(clock)
        self._plans = {
            name: source._sampling_plan(neighborhood)[1]
            for name, neighborhood in sample.neighborhoods.items()
        }

    @classmethod
    def for_anchor(
        cls,
        source: Any,
        schema: DataSchema,
        sample: SampleSpec,
        request: Any,
        layout: NativeLayout,
    ) -> NativeGraphs:
        """Read the unedited sample's native uniform draws, once."""

        picks: dict[tuple[str, Any], list[Any]] = {}
        uniform = any(item.strategy == "uniform" for item in _traversals(sample))
        if uniform:
            tables = {table.name: table for table in schema.tables}
            cutoff = source._cutoff(request.as_of_time)
            root = GraphRoot(request.sample_id, request.entity_id, cutoff)
            for name in sample.neighborhoods:
                _neighborhood, events, physical = source._sample_graph_events(sample, name, [root])
                nodes: dict[str, list[int]] = defaultdict(list)
                for event in events:
                    if event["type"] == "node":
                        table = source._node_types[event["type_id"]]
                        nodes[table].extend(source._column(event["batch"], "id_b"))
                identity = {}
                for table, ids in nodes.items():
                    key = tables[table].primary_key
                    identity[table] = (
                        ids
                        if key is None
                        else source._feature_arrays(table, ids, (key,))[key].to_pylist()
                    )
                for event in events:
                    if event["type"] != "edge":
                        continue
                    relation = source._relations_by_id[event["rel_id"]]
                    if relation["name"] not in physical:
                        continue
                    batch = event["batch"]
                    for left, right in zip(
                        source._column(batch, "id_a"), source._column(batch, "id_b"), strict=True
                    ):
                        picks.setdefault(
                            (relation["name"], identity[relation["src_type"]][left]), []
                        ).append(identity[relation["dst_type"]][right])
        return cls(source, schema, sample, layout, picks)

    # -- one walk --

    def bind(self, base: Any) -> None:
        """Take the unedited rows, the variants' sample builder before any edit."""

        self._stored = {
            table: {self._identity(table, row): row for row in rows}
            for table, rows in base._tables.items()
        }

    def _identity(self, table: str, row: Any) -> Any:
        key = self._tables[table].primary_key
        return row.ordinal if key is None else row.values[key]

    def _stored_row(self, table: str, row: Any) -> Any:
        """The stored row ``row`` is a version of, or ``None`` for an inserted row."""

        identity = self._identity(table, row)
        stored = self._stored.get(table, {}).get(identity)
        if stored is None or stored.ordinal != row.ordinal:
            return None  # inserted, perhaps under a deleted row's key
        return stored if identity in self._node_ids.get(table, {}) else None

    def _storage(self, table: str, row: Any) -> tuple[int, int]:
        if self._stored_row(table, row) is None:
            return (1, row.ordinal)
        return (0, self._node_ids[table][self._identity(table, row)])

    def _reshapes(self, builder: Any) -> bool:
        """Whether ``builder``'s edits insert, delete or relink a graph row, or move it in time."""

        known = self._reshaped.get(id(builder))
        if known is not None and known[0] is builder:
            return known[1]
        result = False
        for table, delta in getattr(builder, "_delta", {}).items():
            columns = self._structure.get(table)
            if columns is None:
                continue
            old = {self._identity(table, row): row for row in delta.old}
            new = {self._identity(table, row): row for row in delta.new}
            result = old.keys() != new.keys() or any(
                new[key].ordinal != row.ordinal
                or any(new[key].values[column] != row.values[column] for column in columns)
                for key, row in old.items()
            )
            if result:
                break
        self._reshaped[id(builder)] = (builder, result)
        return result

    def _adjacency(
        self, builder: Any, physical: str, table: str, column: str, value: Any
    ) -> list[tuple]:
        """``(time, row, known)`` of the rows whose ``column`` is ``value``, in adjacency order.

        Newest first; rows of equal time keep the stored index's order. A row
        is ``known`` when it is stored with its time and this link unchanged,
        so the stored order holds for it; others come after the known rows of
        their time.
        """

        rows = builder._index(table, column).get(value, ())
        # Index entries no edit touched are the same objects in every variant.
        known = self._sorted.get((id(rows), physical))
        if known is not None and known[0] is rows:
            return known[1]
        clock = table_clock(self._tables[table])
        keyed = []
        for row in rows:
            time = None if clock is None else timestamp_to_epoch(row.values[clock])
            rank = self._ranks.get((physical, self._identity(table, row)))
            stored = self._stored_row(table, row)
            same = (
                rank is not None
                and stored is not None
                and stored.values[column] == row.values[column]
                and (clock is None or stored.values[clock] == row.values[clock])
            )
            order = (rank if same else _EVERY, self._storage(table, row))
            keyed.append(((order if time is None else (-time, *order)), time, row, same))
        keyed.sort(key=lambda item: item[0])
        result = [(time, row, same) for _key, time, row, same in keyed]
        self._sorted[(id(rows), physical)] = (rows, result)
        return result

    def _select(
        self,
        builder: Any,
        root: GraphRoot,
        table: str,
        row: Any,
        traversal: GraphSample,
        physical: str,
        seed: int,
    ) -> tuple[str, list[Any]]:
        relation = self._relations[traversal.relation]
        if traversal.direction == "forward":
            source_key, target, target_key = (
                relation.left_key,
                relation.right_table,
                relation.right_key,
            )
        else:
            source_key, target, target_key = (
                relation.right_key,
                relation.left_table,
                relation.left_key,
            )
        value = row.values[source_key]
        if value is None:
            return target, []
        adjacency = self._adjacency(builder, physical, target, target_key, value)
        if traversal.strategy == "recent":
            chosen = []
            for time, item, _same in adjacency:
                if time <= root.cutoff:
                    chosen.append(item)
                    if len(chosen) == traversal.fanout:
                        break
            _require_stored_order(adjacency, chosen, target)
            return target, chosen
        candidates = [item for _time, item, _same in adjacency]
        if len(candidates) <= traversal.fanout:
            _require_stored_order(adjacency, candidates, target)
            return target, candidates
        if self._reshapes(builder):
            raise ValueError(
                f"perturb cannot replay DiskGraph's uniform draw of {target} rows after an "
                "edit that inserts, deletes or relinks a graph row or changes its time; "
                "use recent hops or InMemoryEngine (see the limitations page)"
            )
        # No edit changed the graph, so the walk and this hop's draw are sample 0's.
        here = self._identity(table, row)
        by_identity = {self._identity(target, item): item for item in candidates}
        return target, [by_identity[key] for key in self._picks[(physical, here)]]

    def walk(self, builder: Any, name: str, root: GraphRoot, seed: int) -> _Walk:
        """The native walk of neighborhood ``name`` from ``root`` over ``builder``'s rows."""

        neighborhood = self._sample.neighborhoods[name]
        entity = self._sample.entity.table
        (anchor,) = builder._index(entity, self._tables[entity].primary_key).get(root.entity_id)
        nodes: dict[str, list[tuple[int, Any, Any]]] = defaultdict(list)
        local: dict[tuple[str, Any], int] = {}
        edges: dict[str, list[tuple[int, int, int]]] = defaultdict(list)

        def visit(hop: int, table: str, row: Any) -> tuple[int, bool]:
            key = (table, self._identity(table, row))
            if key in local:
                return local[key], False
            local[key] = len(nodes[table])
            nodes[table].append((hop, key[1], row))
            return local[key], True

        visit(0, entity, anchor)
        frontier: dict[str, list[Any]] = {entity: [anchor]}
        for hop, layer in enumerate(neighborhood.layers, start=1):
            by_relation = {
                self._mapping[item.relation][item.direction]: item for item in layer.samples
            }
            reached: dict[str, list[Any]] = defaultdict(list)
            for table in sorted(frontier, key=self._type_order.__getitem__):
                relations = sorted(
                    (name for name in by_relation if self._relation_source[name] == table),
                    key=self._relation_order.__getitem__,
                )
                for row in sorted(frontier[table], key=lambda item: self._storage(table, item)):
                    source = local[(table, self._identity(table, row))]
                    for physical in relations:
                        target, chosen = self._select(
                            builder, root, table, row, by_relation[physical], physical, seed
                        )
                        for item in chosen:
                            index, new = visit(hop, target, item)
                            if new:
                                reached[target].append(item)
                            edges[physical].append((hop, source, index))
            frontier = reached
        return _Walk(dict(nodes), dict(edges))

    # -- one batch --

    def sample(
        self,
        sample: SampleSpec,
        spec: Any,
        state: Any,
        roots: Sequence[tuple[GraphRoot, Any]],
        seed: int,
        walkers: Sequence[NativeGraphs] | None = None,
    ) -> tuple[dict[str, Any], list[Any]]:
        """One batch's graph, each root walked over its own rows, laid out as DiskGraph does.

        Several samples are laid out hop by hop, then sample by sample. Also
        returns each sample's nodes and edges, to compare variants. Each root
        is walked by its own anchor's ``walkers`` entry, by default this one.
        """

        neighborhood = sample.neighborhoods[spec.source]
        plan = self._plans[spec.source]
        hops = len(neighborhood.layers)
        walkers = walkers or [self] * len(roots)
        walks = [
            walker.walk(builder, spec.source, root, seed)
            for (root, builder), walker in zip(roots, walkers, strict=True)
        ]
        logical = sorted({item.relation for layer in neighborhood.layers for item in layer.samples})
        tables = {sample.entity.table, *spec.node_fields}
        for name in logical:
            tables.update((self._relations[name].left_table, self._relations[name].right_table))

        # Batch position of each (sample, table, index in the sample's walk).
        position: dict[tuple[int, str, int], int] = {}
        nodes, node_counts = {}, {}
        for table in sorted(tables):
            items = sorted(
                (hop, owner, local, row)
                for owner, walk in enumerate(walks)
                for local, (hop, _identity, row) in enumerate(walk.nodes.get(table, ()))
            )
            for index, (_hop, owner, local, _row) in enumerate(items):
                position[(owner, table, local)] = index
            nodes[table] = self._nodes(table, [(owner, row) for _h, owner, _l, row in items], state)
            node_counts[table] = _per_hop((hop for hop, *_rest in items), range(hops + 1))
        ends = {}
        for physical, name in plan.items():
            relation = self._relations[name]
            forward = physical == self._mapping[name]["forward"]
            ends[physical] = (
                (relation.left_table, relation.right_table)
                if forward
                else (relation.right_table, relation.left_table)
            )
        pairs: dict[str, list[tuple[int, int, int]]] = {}
        for physical, (left, right) in ends.items():
            items = sorted(
                (hop, owner, order, position[(owner, left, a)], position[(owner, right, b)])
                for owner, walk in enumerate(walks)
                for order, (hop, a, b) in enumerate(walk.edges.get(physical, ()))
            )
            pairs[physical] = [(hop, a, b) for hop, _owner, _order, a, b in items]
        signatures = [
            (
                {
                    table: [(identity, row.values) for _hop, identity, row in items]
                    for table, items in walk.nodes.items()
                },
                walk.edges,
            )
            for walk in walks
        ]
        if spec.topology == "sampled":
            edges = {
                physical: {
                    "index": _index([(a, b) for _hop, a, b in items]),
                    "source_type": ends[physical][0],
                    "destination_type": ends[physical][1],
                    "relation": plan[physical],
                    "direction": (
                        "forward"
                        if physical == self._mapping[plan[physical]]["forward"]
                        else "reverse"
                    ),
                }
                for physical, items in pairs.items()
            }
            edge_counts = {
                physical: _per_hop((hop for hop, _a, _b in items), range(1, hops + 1))
                for physical, items in pairs.items()
            }
            graph = {
                "nodes": nodes,
                "edges": edges,
                "num_sampled_nodes": node_counts,
                "num_sampled_edges": edge_counts,
            }
            return graph, signatures
        # Relations topology: each relation left to right, first occurrence of each pair.
        oriented: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for physical, name in plan.items():
            items = [(a, b) for _hop, a, b in pairs[physical]]
            forward = physical == self._mapping[name]["forward"]
            oriented[name].extend(items if forward else [(b, a) for a, b in items])
        edges = {}
        for name in logical:
            index = _index(oriented.get(name, []))
            if index.shape[1] > 1:
                index = torch.from_numpy(self._native._first_occurrences(index.numpy()))
            edges[name] = {
                "index": index,
                "source_type": self._relations[name].left_table,
                "destination_type": self._relations[name].right_table,
            }
        return {"nodes": nodes, "edges": edges}, signatures

    def _nodes(self, table: str, items: list[tuple[int, Any]], state: Any) -> dict[str, Any]:
        import pyarrow as pa

        definition = self._tables[table]
        key = definition.primary_key
        ids = [row.ordinal if key is None else row.values[key] for _owner, row in items]
        return {
            "ids": self._native._graph_node_ids(
                pa.array(ids, pa.uint64() if key is None else definition.columns[key].to_arrow())
            ),
            "batch": torch.tensor([owner for owner, _row in items], dtype=torch.long),
            "features": {
                field: encoder.encode_arrow(
                    pa.array(
                        [row.values[field] for _owner, row in items],
                        definition.columns[field].to_arrow(),
                    )
                )
                for field, encoder in state.get(table, {}).items()
            },
        }


def _require_stored_order(adjacency: Sequence[tuple], chosen: Sequence[Any], table: str) -> None:
    """Refuse keeping a row among equally timed rows whose index order an edit changed.

    Rows of a table without a clock all have equal time.
    """

    groups: dict[Any, list[bool]] = defaultdict(list)
    for time, _row, same in adjacency:
        groups[time].append(same)
    kept = {id(item) for item in chosen}
    for time, item, _same in adjacency:
        group = groups[time]
        if id(item) in kept and len(group) > 1 and not all(group):
            raise ValueError(
                f"perturb cannot replay DiskGraph's order among {table} rows of equal time, "
                "or of a table without a clock, after an edit inserts, relinks or moves one of "
                "them; an index built from the edited data could order them differently (see "
                "the limitations page)"
            )


def _per_hop(hops: Iterable[int], every: range) -> list[int]:
    counts = dict.fromkeys(every, 0)
    for hop in hops:
        counts[hop] += 1
    return list(counts.values())


def _index(pairs: Sequence[tuple[int, int]]) -> torch.Tensor:
    if not pairs:
        return torch.empty((2, 0), dtype=torch.long)
    return torch.tensor(pairs, dtype=torch.long).t().contiguous()
