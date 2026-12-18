# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One record format for explanations, tied to the model and contract they explain.

An `Explanation` is one (anchor, output, method) result, or a global result
keyed by column, table or unit. `Explanations` writes them to Parquet or JSON
and reads them back equal; `Artifact.with_explanations` stores them in the
artifact's ``explanations/`` folder.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import numpy as np
import torch

__all__ = [
    "Attribution",
    "Explanation",
    "Explanations",
    "ModelIdentity",
    "weights_fingerprint",
]

FORMAT = "kumo.pytorch.explanations"
VERSION = 1


# -- values -------------------------------------------------------------------------


def _plain(value: Any) -> Any:
    """NumPy, torch and pandas scalars as Python values, recursively.

    Pandas and NumPy nulls (``NA``, ``NaT``) become ``None``. A time with
    nanoseconds becomes an Arrow ``timestamp("ns", "UTC")`` scalar, the form the
    package's tagged JSON keeps whole (a time without a zone is read as UTC);
    other times become ``datetime``.
    """

    if type(value).__name__ in ("NAType", "NaTType"):
        return None
    if isinstance(value, torch.Tensor):
        value = value.item() if value.ndim == 0 else value.tolist()
    if isinstance(value, np.datetime64):
        if np.isnat(value):
            return None
        nanos = int(value.astype("datetime64[ns]").astype(np.int64))
        if nanos % 1000:
            return _nanoseconds(nanos)
        value = value.astype("datetime64[us]").item()
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if type(value).__name__ == "Timestamp" and hasattr(value, "to_pydatetime"):
        if value.nanosecond:
            return _nanoseconds(int(value.value))
        value = value.to_pydatetime()
    if isinstance(value, Mapping):
        return {_plain(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return tuple(_plain(item) for item in value)
    return value


def _nanoseconds(value: int) -> Any:
    import pyarrow as pa

    return pa.scalar(value, pa.int64()).cast(pa.timestamp("ns", tz="UTC"))


def _encoded(value: Any) -> Any:
    from kumo.pytorch.spec import _encode

    return _encode(_plain(value))


def _canonical(value: Any) -> Any:
    """``value`` as it reads back from JSON: lists as tuples, tagged scalars restored.

    Keys keep their type: an int, a string, bytes, a date or a datetime
    (time zone included) each come back as themselves.
    """

    from kumo.pytorch.spec import _decode

    return _decode(json.loads(json.dumps(_encoded(value), allow_nan=False)))


def _text(value: Any) -> str | None:
    return None if value is None else json.dumps(_encoded(value), sort_keys=True, allow_nan=False)


def _untext(text: str | None) -> Any:
    from kumo.pytorch.spec import _decode

    return None if text is None else _decode(json.loads(text))


def _float(value: Any) -> float | None:
    return None if value is None else float(_plain(value))


def _same_float(left: float | None, right: float | None) -> bool:
    if left is None or right is None:
        return left is right
    return left == right or (math.isnan(left) and math.isnan(right))


# -- identity -----------------------------------------------------------------------


def weights_fingerprint(state: Mapping[str, torch.Tensor]) -> str:
    """SHA-256 of a model's ``state_dict()``: names, dtypes, shapes and bytes, in name order."""

    digest = hashlib.sha256()
    for name in sorted(state):
        tensor = state[name].detach().cpu().contiguous()
        header = json.dumps([name, str(tensor.dtype), list(tensor.shape)])
        digest.update(header.encode() + b"\0")
        digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return "sha256:" + digest.hexdigest()


@dataclass(frozen=True)
class ModelIdentity:
    """The model an explanation explains: its artifact, contract, weights and package version.

    Build it with `ModelIdentity.of`.

    :param artifact: the artifact's ``artifact_fingerprint`` (its manifest).
    :param contract: `DataLoaderSpec.fingerprint`.
    :param inputs: `DataLoaderSpec.input_fingerprint`.
    :param weights: `weights_fingerprint` of the model's state, or ``None``
        for a model without one: an adapter needs only ``score``, so a model
        served elsewhere or outside torch has no state to hash. A record
        without it fails `Explanations.check` when weights are given.
    :param version: the ``kumo.pytorch`` version that wrote the record.
    """

    artifact: str
    contract: str
    inputs: str
    weights: str | None = None
    version: str = ""

    @classmethod
    def of(cls, artifact: Any, weights: Mapping[str, torch.Tensor] | None = None) -> ModelIdentity:
        """The identity of an `Artifact` or `Task`, and of ``weights``, a ``state_dict()``."""

        from kumo.pytorch.__about__ import __version__

        if not hasattr(artifact, "manifest"):
            artifact = artifact.to_artifact()
        return cls(
            artifact=artifact.manifest["artifact_fingerprint"],
            contract=artifact.contract.fingerprint,
            inputs=artifact.contract.input_fingerprint,
            weights=None if weights is None else weights_fingerprint(weights),
            version=__version__,
        )


# -- records ------------------------------------------------------------------------


@dataclass(frozen=True)
class Attribution:
    """One player's attribution, keyed by where it comes from.

    A player is a source cell or row (``table``, ``key``, ``column``,
    ``time``), an explanation unit (``unit``, ``label``, ``path``, with the
    source ``keys`` it groups), an input element (``input``, ``field``,
    ``index``), or, in a global record, a column, table or unit name alone.
    Fields that don't apply are ``None`` (or empty).

    :param value: the attribution.
    :param table: the source table.
    :param key: the row's primary key, or its row ID for a keyless table.
    :param column: the source column.
    :param time: the row's clock value, as provenance reports it.
    :param unit: the `Unit` name.
    :param label: the unit's label (`UnitInstance.label`).
    :param path: the labels of the units it is within, outermost first, then its own.
    :param keys: the source keys of the unit's rows.
    :param input: the batch input.
    :param field: the input's field.
    :param index: the element's index in that input.
    """

    value: float
    table: str | None = None
    key: Any = None
    column: str | None = None
    time: Any = None
    unit: str | None = None
    label: Any = None
    path: tuple[Any, ...] = ()
    keys: tuple[Any, ...] = ()
    input: str | None = None
    field: str | None = None
    index: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "value", float(_plain(self.value)))
        for name in ("key", "time", "label", "path", "keys"):
            object.__setattr__(self, name, _canonical(getattr(self, name)))
        object.__setattr__(self, "index", tuple(int(i) for i in _plain(self.index)))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Attribution):
            return NotImplemented
        return _same_float(self.value, other.value) and all(
            getattr(self, f.name) == getattr(other, f.name) for f in fields(self)[1:]
        )

    __hash__ = None  # type: ignore[assignment]

    @classmethod
    def of_unit(cls, instance: Any, value: float) -> Attribution:
        """The attribution of a `UnitInstance`: its unit, label, path, table, column and keys."""

        return cls(
            value=value,
            table=instance.table,
            column=instance.column,
            unit=instance.unit,
            label=instance.label,
            path=instance.path,
            keys=instance.keys,
        )

    @classmethod
    def from_decoded(cls, table: Any, *, valid_only: bool = True) -> tuple[Attribution, ...]:
        """Attributions from `decode` or a bridge's result: one per input element.

        Padding elements (``valid`` false) are left out unless ``valid_only`` is false.
        """

        rows = table.to_pylist()
        return tuple(
            cls(
                value=row["attribution"],
                table=row["table"],
                key=row["key"],
                column=row["column"],
                time=row["time"],
                input=row["input"],
                field=row["field"],
                index=tuple(row["index"]),
            )
            for row in rows
            if not valid_only or row.get("valid") is not False
        )


_ANY = ("sample_id", "entity_id", "as_of_time", "candidate", "horizon")


@dataclass(frozen=True, eq=False)
class Explanation:
    """One explanation: of one anchor's output by one method, or global.

    A local record names its anchor (``sample_id``, ``entity_id``,
    ``as_of_time``); a global one (``scope="global"``, for permutation
    importance or column scores) leaves them ``None`` and keys its
    attributions by column, table or unit.

    For an additive method (Shapley values, integrated gradients),
    ``prediction`` is the score explained and ``baseline_score`` the score
    with every player absent, so `residual` is what the attributions leave
    unexplained.

    Values that aren't strings or numbers (keys, times, parameters) are kept
    with their types: they read back from Parquet and JSON as they were given,
    with lists as tuples.

    :param method: the method's name, such as ``"kernel_shap"``.
    :param identity: the `ModelIdentity` explained.
    :param attributions: one `Attribution` per player.
    :param parameters: the method's parameters (samples, seed, steps), JSON-like.
    :param scope: ``"local"`` or ``"global"``.
    :param sample_id: the anchor's sample ID.
    :param entity_id: the anchor's entity.
    :param as_of_time: the anchor's as-of time.
    :param output: the explained output's name: a class, the regression
        target, or a candidate slot (`ModelAdapter.output_names`).
    :param candidate: the candidate explained, for link prediction.
    :param horizon: the target's horizon, when the target names one.
    :param prediction: the score explained.
    :param baseline_score: the score with every player at its baseline.
    :param additive: whether the attributions should sum to
        ``prediction - baseline_score``.
    :param baselines: the baseline of each column, as rows of `Baselines.record`.
    :param units: the `Unit` definitions the players come from.
    :param units_fingerprint: their identity (`DataLoaderSpec.units_fingerprint`).
    """

    method: str
    identity: ModelIdentity
    attributions: tuple[Attribution, ...]
    parameters: Mapping[str, Any] = field(default_factory=dict)
    scope: str = "local"
    sample_id: Any = None
    entity_id: Any = None
    as_of_time: Any = None
    output: str | None = None
    candidate: Any = None
    horizon: Any = None
    prediction: float | None = None
    baseline_score: float | None = None
    additive: bool = False
    baselines: tuple[Mapping[str, Any], ...] = ()
    units: Mapping[str, Any] = field(default_factory=dict)
    units_fingerprint: str | None = None

    def __post_init__(self) -> None:
        if self.scope not in ("local", "global"):
            raise ValueError(f"scope must be 'local' or 'global', not {self.scope!r}")
        if self.scope == "global" and any(
            getattr(self, name) is not None for name in ("sample_id", "entity_id", "as_of_time")
        ):
            raise ValueError("a global explanation names no anchor")
        if not isinstance(self.identity, ModelIdentity):
            raise TypeError("identity must be a ModelIdentity; build it with ModelIdentity.of")
        attributions = tuple(self.attributions)
        if not all(isinstance(item, Attribution) for item in attributions):
            raise TypeError("attributions must be Attribution records")
        object.__setattr__(self, "attributions", attributions)
        for name in _ANY:
            object.__setattr__(self, name, _canonical(getattr(self, name)))
        object.__setattr__(self, "parameters", _canonical(dict(self.parameters)))
        object.__setattr__(self, "prediction", _float(self.prediction))
        object.__setattr__(self, "baseline_score", _float(self.baseline_score))
        object.__setattr__(self, "additive", bool(self.additive))
        baselines = self.baselines
        if hasattr(baselines, "to_pylist"):
            baselines = baselines.to_pylist()
        object.__setattr__(self, "baselines", tuple(_canonical(dict(r)) for r in baselines))
        units = dict(self.units)
        if units:
            from kumo.pytorch.contract.units import Unit
            from kumo.pytorch.units import units_fingerprint

            wrong = sorted(name for name, unit in units.items() if not isinstance(unit, Unit))
            if wrong:
                raise TypeError(
                    f"units {wrong} are not contract Unit declarations (kumo.pytorch.Unit); "
                    "a record names the declarations its players come from"
                )

            fingerprint = units_fingerprint(units)
            if self.units_fingerprint not in (None, fingerprint):
                raise ValueError(
                    f"units_fingerprint {self.units_fingerprint} is not that of units, "
                    f"{fingerprint}"
                )
            object.__setattr__(self, "units_fingerprint", fingerprint)
        object.__setattr__(self, "units", units)

    @property
    def residual(self) -> float | None:
        """``prediction - baseline_score - sum(attributions)``; ``None`` unless ``additive``."""

        if not self.additive or self.prediction is None or self.baseline_score is None:
            return None
        return self.prediction - self.baseline_score - math.fsum(a.value for a in self.attributions)

    def to_dict(self) -> dict[str, Any]:
        """The record as JSON-ready values; `from_dict` reads it back equal."""

        from kumo.pytorch.spec import _encode

        out: dict[str, Any] = {}
        for item in fields(self):
            value = getattr(self, item.name)
            if item.name == "identity":
                out[item.name] = {f.name: getattr(value, f.name) for f in fields(value)}
            elif item.name == "attributions":
                out[item.name] = [
                    {f.name: _encoded(getattr(a, f.name)) for f in fields(a)} for a in value
                ]
            elif item.name == "units":
                out[item.name] = {name: _encode(unit) for name, unit in value.items()}
            else:
                out[item.name] = _encoded(value)
        out["residual"] = _encoded(self.residual)
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Explanation:
        """Read a record written by `to_dict`."""

        from kumo.pytorch.spec import _decode

        known = {item.name for item in fields(cls)}
        values = {k: _decode(v) for k, v in data.items() if k in known}
        values["identity"] = ModelIdentity(**data["identity"])
        values["attributions"] = tuple(
            Attribution(**{k: _decode(v) for k, v in a.items()}) for a in data["attributions"]
        )
        values["parameters"] = _decode(data.get("parameters", {}))
        values["units"] = {k: _decode(v) for k, v in data.get("units", {}).items()}
        return cls(**values)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Explanation):
            return NotImplemented
        floats = ("prediction", "baseline_score")
        return all(_same_float(getattr(self, n), getattr(other, n)) for n in floats) and all(
            getattr(self, f.name) == getattr(other, f.name)
            for f in fields(self)
            if f.name not in floats
        )

    __hash__ = None  # type: ignore[assignment]


# -- collections and files ----------------------------------------------------------


def _schema() -> Any:
    import pyarrow as pa

    attribution = pa.struct(
        [
            ("value", pa.float64()),
            ("table", pa.string()),
            ("key", pa.string()),
            ("column", pa.string()),
            ("time", pa.string()),
            ("unit", pa.string()),
            ("label", pa.string()),
            ("path", pa.string()),
            ("keys", pa.string()),
            ("input", pa.string()),
            ("field", pa.string()),
            ("index", pa.list_(pa.int64())),
        ]
    )
    return pa.schema(
        [
            ("method", pa.string()),
            ("scope", pa.string()),
            ("sample_id", pa.string()),
            ("entity_id", pa.string()),
            ("as_of_time", pa.string()),
            ("output", pa.string()),
            ("candidate", pa.string()),
            ("horizon", pa.string()),
            ("prediction", pa.float64()),
            ("baseline_score", pa.float64()),
            ("residual", pa.float64()),
            ("additive", pa.bool_()),
            ("parameters", pa.string()),
            ("baselines", pa.string()),
            ("units", pa.string()),
            ("units_fingerprint", pa.string()),
            ("artifact_fingerprint", pa.string()),
            ("contract_fingerprint", pa.string()),
            ("input_fingerprint", pa.string()),
            ("weights_fingerprint", pa.string()),
            ("kumo_pytorch_version", pa.string()),
            ("attributions", pa.list_(attribution)),
        ],
        metadata={b"format": FORMAT.encode(), b"version": str(VERSION).encode()},
    )


_TEXT_FIELDS = ("key", "time", "label", "path", "keys")


@dataclass(frozen=True)
class Explanations(Sequence[Explanation]):
    """A list of `Explanation` records that writes to Parquet and JSON and reads back equal.

    In Parquet, one row per record, with its attributions as a list of
    structs. Keys, labels, times and other values that aren't plain strings or
    numbers are stored as tagged JSON text (for example ``{"$bytes": ...}``),
    so mixed key types, bytes, timestamps and nulls keep their types.
    """

    records: tuple[Explanation, ...] = ()

    def __post_init__(self) -> None:
        records = tuple(self.records)
        if not all(isinstance(r, Explanation) for r in records):
            raise TypeError("Explanations holds Explanation records")
        object.__setattr__(self, "records", records)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index):  # type: ignore[override]
        return self.records[index]

    def __iter__(self) -> Iterator[Explanation]:
        return iter(self.records)

    def __add__(self, other: Iterable[Explanation]) -> Explanations:
        return Explanations((*self.records, *other))

    # -- Arrow and Parquet

    def to_arrow(self) -> Any:
        """The records as an Arrow table, one row each."""

        import pyarrow as pa

        rows = []
        for record in self.records:
            identity = record.identity
            rows.append(
                {
                    "method": record.method,
                    "scope": record.scope,
                    **{name: _text(getattr(record, name)) for name in _ANY},
                    "output": record.output,
                    "prediction": record.prediction,
                    "baseline_score": record.baseline_score,
                    "residual": record.residual,
                    "additive": record.additive,
                    "parameters": _text(record.parameters),
                    "baselines": _text(record.baselines),
                    "units": json.dumps(record.to_dict()["units"], sort_keys=True),
                    "units_fingerprint": record.units_fingerprint,
                    "artifact_fingerprint": identity.artifact,
                    "contract_fingerprint": identity.contract,
                    "input_fingerprint": identity.inputs,
                    "weights_fingerprint": identity.weights,
                    "kumo_pytorch_version": identity.version,
                    "attributions": [
                        {
                            "value": a.value,
                            "table": a.table,
                            "column": a.column,
                            "unit": a.unit,
                            "input": a.input,
                            "field": a.field,
                            "index": list(a.index),
                            **{
                                name: None
                                if _is_empty(name, getattr(a, name))
                                else _text(getattr(a, name))
                                for name in _TEXT_FIELDS
                            },
                        }
                        for a in record.attributions
                    ],
                }
            )
        return pa.Table.from_pylist(rows, schema=_schema())

    @classmethod
    def from_arrow(cls, table: Any) -> Explanations:
        """Read records from `to_arrow`'s table."""

        metadata = table.schema.metadata or {}
        if metadata.get(b"format") != FORMAT.encode():
            raise ValueError("not an explanations table: its schema names no explanations format")
        if int(metadata.get(b"version", b"0")) > VERSION:
            raise ValueError(f"explanations version {metadata[b'version'].decode()} is newer")
        from kumo.pytorch.spec import _decode

        records = []
        for row in table.to_pylist():
            units = json.loads(row["units"]) if row["units"] else {}
            record = Explanation(
                method=row["method"],
                identity=ModelIdentity(
                    artifact=row["artifact_fingerprint"],
                    contract=row["contract_fingerprint"],
                    inputs=row["input_fingerprint"],
                    weights=row["weights_fingerprint"],
                    version=row["kumo_pytorch_version"],
                ),
                attributions=tuple(
                    Attribution(
                        value=a["value"],
                        table=a["table"],
                        column=a["column"],
                        unit=a["unit"],
                        input=a["input"],
                        field=a["field"],
                        index=tuple(a["index"] or ()),
                        **{
                            name: _untext(a[name]) if a[name] is not None else _empty(name)
                            for name in _TEXT_FIELDS
                        },
                    )
                    for a in row["attributions"]
                ),
                parameters=_untext(row["parameters"]) or {},
                scope=row["scope"],
                **{name: _untext(row[name]) for name in _ANY},
                output=row["output"],
                prediction=row["prediction"],
                baseline_score=row["baseline_score"],
                additive=row["additive"],
                baselines=_untext(row["baselines"]) or (),
                units={name: _decode(unit) for name, unit in units.items()},
                units_fingerprint=row["units_fingerprint"],
            )
            if not _same_float(record.residual, row["residual"]):
                raise ValueError(
                    f"explanation {len(records)} ({record.method}): its residual does not "
                    "match its prediction, baseline score and attributions"
                )
            records.append(record)
        return cls(tuple(records))

    def parquet_bytes(self) -> bytes:
        """The Parquet file `write_parquet` writes."""

        import pyarrow as pa
        import pyarrow.parquet as pq

        sink = pa.BufferOutputStream()
        pq.write_table(self.to_arrow(), sink)
        return sink.getvalue().to_pybytes()

    def write_parquet(self, path: str | Path) -> None:
        """Write the records to one Parquet file."""

        Path(path).write_bytes(self.parquet_bytes())

    @classmethod
    def read_parquet(cls, path: str | Path | bytes) -> Explanations:
        """Read a file written by `write_parquet`, or its bytes."""

        import pyarrow as pa
        import pyarrow.parquet as pq

        source = pa.BufferReader(path) if isinstance(path, bytes) else str(path)
        return cls.from_arrow(pq.read_table(source))

    # -- JSON

    def to_json(self) -> str:
        """The records as one JSON document; `from_json` reads it back equal."""

        document = {
            "format": FORMAT,
            "version": VERSION,
            "records": [record.to_dict() for record in self.records],
        }
        return json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n"

    @classmethod
    def from_json(cls, text: str) -> Explanations:
        """Read a document written by `to_json`."""

        document = json.loads(text)
        if not isinstance(document, dict) or document.get("format") != FORMAT:
            raise ValueError(f"not an explanations document: its format is not {FORMAT!r}")
        if document.get("version", 0) > VERSION:
            raise ValueError(f"explanations version {document['version']} is newer")
        from kumo.pytorch.spec import _decode

        records = []
        for data in document["records"]:
            record = Explanation.from_dict(data)
            if not _same_float(record.residual, _decode(data.get("residual"))):
                raise ValueError(
                    f"explanation {len(records)} ({record.method}): its residual does not "
                    "match its prediction, baseline score and attributions"
                )
            records.append(record)
        return cls(tuple(records))

    # -- checks and conversions

    def check(self, artifact: Any, weights: Mapping[str, torch.Tensor] | None = None) -> None:
        """Refuse records written for another artifact, contract or (when given) weights."""

        expected = ModelIdentity.of(artifact, weights)
        for index, record in enumerate(self.records):
            pairs = [("artifact", record.identity.artifact, expected.artifact)]
            pairs.append(("contract", record.identity.contract, expected.contract))
            if weights is not None:
                pairs.append(("weights", record.identity.weights, expected.weights))
            for name, got, want in pairs:
                if got != want:
                    raise ValueError(
                        f"explanation {index} ({record.method}) was written for {name} "
                        f"{got}, not this one's {want}"
                    )

    def to_gradient_score(self, *, absolute: bool = True) -> Any:
        """Column scores as a ``kumoapi.explain.GraphGradientScore``, for the platform UI.

        Sums each (table, column) over the records' attributions that name
        both; with ``absolute``, their absolute values, as the platform's
        column scores are magnitudes. Requires ``kumoapi``.
        """

        try:
            from kumoapi.explain import GraphGradientScore
        except ImportError as error:
            raise ImportError("to_gradient_score requires kumoapi (kumo-api)") from error
        scores = GraphGradientScore()
        for record in self.records:
            for a in record.attributions:
                if a.table is None or a.column is None:
                    continue
                table = scores[a.table]
                value = abs(a.value) if absolute else a.value
                table[a.column] = table.columns.get(a.column, 0.0) + value
        return scores


def _empty(name: str) -> Any:
    return () if name in ("path", "keys") else None


def _is_empty(name: str, value: Any) -> bool:
    """Whether ``value`` is ``name``'s default, which Parquet stores as null."""

    return value is None if name not in ("path", "keys") else value == ()
