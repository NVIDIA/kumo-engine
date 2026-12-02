# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Execute documented guard cells with local readers; no SDK, cloud or GPU required."""
import contextlib
import io
import re
import sqlite3
import unittest
import warnings
from pathlib import Path
from types import SimpleNamespace

SKILLS = Path(__file__).resolve().parents[1] / 'skills'
REFERENCE = SKILLS / 'kumoai-reference' / 'references'


def block(path, heading):
    section = path.read_text().split(heading, 1)[1]
    return re.search(r'```python\n(.*?)```', section, re.S)[1]


class CountIf:
    def __init__(self):
        self.count = 0

    def step(self, value):
        self.count += bool(value)

    def finalize(self):
        # Snowflake COUNT_IF returns NULL when no rows match.
        return self.count or None


class Session:
    def __init__(self):
        self.db = sqlite3.connect(':memory:')
        self.db.row_factory = sqlite3.Row
        self.db.create_aggregate('COUNT_IF', 1, CountIf)
        self.db.create_function('IFF', 3, lambda cond, yes, no: yes if cond else no)
        self.db.create_function('TO_VARCHAR', 1, lambda x: None if x is None else str(x))
        self.db.create_function('LPAD', 3, lambda s, w, c: None if s is None or w is None
                                else s.rjust(w, c)[:w])

    def sql(self, query):
        rows = self.db.execute(query.replace('DB.SC.', '')).fetchall()
        return SimpleNamespace(collect=lambda: rows)

    def table(self, name, column, values):
        self.db.execute(f'CREATE TABLE "{name}" ("{column}" TEXT)')
        self.db.executemany(f'INSERT INTO "{name}" VALUES (?)', [(x,) for x in values])


class DataPrepExamplesTest(unittest.TestCase):
    def run_cell(self, code, **env):
        output = io.StringIO()
        if 'session' in env and 'connector' not in env:
            env['connector'] = SimpleNamespace(session=lambda: env['session'])
        env.setdefault('graph', SimpleNamespace(validate=lambda: None))
        with contextlib.redirect_stdout(output):
            exec(compile(code, '<documented cell>', 'exec'), env)
        return output.getvalue()

    def link_cell(self):
        return block(SKILLS / 'hosts/snowflake-coco/runtime.md', '### 3.2 Link check')

    def link_env(self, child, parent):
        reader = Session()
        reader.table('<child>', '<fk>', child)
        reader.table('<parent>', '<pk>', parent)
        return dict(connector=SimpleNamespace(session=lambda: reader), DATABASE='DB', SCHEMA='SC')

    def test_fully_matched_link_uses_connector_session(self):
        # No active `session` is provided: using it would fail.
        out = self.run_cell(self.link_cell(), **self.link_env(['a', 'b'], ['a', 'b']))
        self.assertIn('2 of 2 non-null rows matched (100.0%)', out)
        self.assertIn('0 unmatched rows', out)

    def test_empty_child_reports_zero_counts(self):
        out = self.run_cell(self.link_cell(), **self.link_env([], ['a']))
        self.assertIn('0 of 0 non-null rows matched', out)
        self.assertIn('0 unmatched rows', out)

    def test_partial_link_reports_unmatched_and_null(self):
        out = self.run_cell(self.link_cell(), **self.link_env(['a', 'x', None], ['a']))
        self.assertIn('1 of 2 non-null rows matched (50.0%)', out)
        self.assertIn('1 unmatched rows, 1 distinct unmatched values; 1 null', out)

    def test_failed_comparison_preserves_cause_and_names(self):
        error = ValueError('incompatible columns')

        def sql(_):
            raise error

        connector = SimpleNamespace(session=lambda: SimpleNamespace(sql=sql))
        with self.assertRaisesRegex(RuntimeError, '<child>.<fk> -> <parent>.<pk>') as caught:
            self.run_cell(self.link_cell(), connector=connector, DATABASE='DB', SCHEMA='SC')
        self.assertIs(caught.exception.__cause__, error)

    def test_incompatible_graph_stops_before_querying_coverage(self):
        def invalid_graph():
            raise ValueError('foreign key child.fk cannot link to primary key parent.pk')

        def forbidden_session():
            self.fail('coverage queried before graph validation succeeded')

        with self.assertRaisesRegex(ValueError, 'cannot link'):
            self.run_cell(self.link_cell(), graph=SimpleNamespace(validate=invalid_graph),
                          connector=SimpleNamespace(session=forbidden_session),
                          DATABASE='DB', SCHEMA='SC')

    def test_connector_session_failure_does_not_fall_back(self):
        def unavailable():
            raise ValueError('unavailable')

        with self.assertRaisesRegex(RuntimeError, 'unresolved comparison'):
            self.run_cell(self.link_cell(), connector=SimpleNamespace(session=unavailable),
                          session=Session(), DATABASE='DB', SCHEMA='SC')

    def snapshot_cell(self):
        example = block(REFERENCE / 'kumo_finetuning_sdk.md', '## 10. Complete verified example')
        return 'DATA_WARNINGS =' + example.split('DATA_WARNINGS =', 1)[1].split('training_table =', 1)[0]

    def test_snapshot_guards_clean_warning_and_accepted_paths(self):
        for message, accepted in [(None, False), ('unrelated warning', False),
                                  ('Snapshot contains 2 duplicate primary-key row(s)', True)]:
            with self.subTest(message=message, accepted=accepted):
                def snapshot():
                    if message:
                        warnings.warn(message)
                    return object()
                out = self.run_cell(self.snapshot_cell(), warnings=warnings,
                                    graph=SimpleNamespace(snapshot=snapshot),
                                    DATA_LOSS_ACCEPTED=accepted)
                if message:
                    self.assertIn(message, out)

    def test_snapshot_stops_on_each_data_warning(self):
        for message in ['duplicate primary-key', 'null or invalid primary key',
                        'invalid values found', 'non-null rows']:
            with self.subTest(message=message):
                def snapshot():
                    warnings.warn(message)
                with self.assertRaisesRegex(RuntimeError, 'stopped before training'):
                    self.run_cell(self.snapshot_cell(), warnings=warnings,
                                  graph=SimpleNamespace(snapshot=snapshot), DATA_LOSS_ACCEPTED=False)

    def test_complete_example_semantic_warning_stops_before_materialization(self):
        example = block(REFERENCE / 'kumo_finetuning_sdk.md', '## 10. Complete verified example')
        cell = 'response = ' + example.split('response = ', 1)[1].split('# 5.', 1)[0]
        for title in ['Semantic Type Mismatch', 'Other warning', None]:
            with self.subTest(title=title):
                response = SimpleNamespace(warnings=[] if title is None else [
                    SimpleNamespace(title=title, message='review the type')])
                query = SimpleNamespace(validate=lambda: response, get_task_type=lambda: 'regression')
                if title == 'Semantic Type Mismatch':
                    with self.assertRaisesRegex(RuntimeError, 'review the type'):
                        self.run_cell(cell, pquery=query)
                else:
                    self.run_cell(cell, pquery=query)

    def test_padding_cannot_truncate_a_longer_key_into_a_match(self):
        code = block(REFERENCE / 'troubleshooting_signals.md',
                     '### Symptom: an edge is declared but the model learns nothing from it')
        reader = Session()
        reader.table('<src_table>', '<fkey>', ['10075', '7', '007'])
        reader.table('<dst_table>', '<pkey>', ['100', '007'])
        # 1/3 exact matches triggers the existing default stop; inspect the padding count there.
        with self.assertRaisesRegex(RuntimeError, '2 would match zero-padded'):
            self.run_cell(code, session=reader, DATABASE='DB', SCHEMA='SC')

    def test_approved_low_coverage_link_can_continue(self):
        code = block(REFERENCE / 'troubleshooting_signals.md',
                     '### Symptom: an edge is declared but the model learns nothing from it')
        reader = Session()
        reader.table('<src_table>', '<fkey>', ['a', 'x', 'y'])
        reader.table('<dst_table>', '<pkey>', ['a'])
        code = code.replace('ACCEPTED_UNMATCHED_LINKS = set()',
                            "ACCEPTED_UNMATCHED_LINKS = {('<src_table>', '<fkey>', '<dst_table>', '<pkey>')}")
        self.assertIn('1 of 3 rows match', self.run_cell(
            code, session=reader, DATABASE='DB', SCHEMA='SC'))

    def test_composite_key_probe_excludes_null_components(self):
        code = block(REFERENCE / 'troubleshooting_signals.md',
                     '### Symptom: row count silently drops after ingestion')
        for scope, expected in [('tenant-b', "['<shared_id_column>']"), (None, 'none')]:
            with self.subTest(scope=scope):
                reader = Session()
                reader.db.execute('CREATE TABLE "<table>" ("<key>" TEXT, "<shared_id_column>" TEXT)')
                reader.db.executemany('INSERT INTO "<table>" VALUES (?, ?)',
                                      [('a', 'tenant-a'), ('a', scope)])
                with self.assertRaises(RuntimeError) as caught:
                    self.run_cell(code, session=reader, DATABASE='DB', SCHEMA='SC')
                self.assertIn('unique together with: ' + expected, str(caught.exception))

    def test_empty_key_is_not_reported_as_duplicate(self):
        code = block(REFERENCE / 'troubleshooting_signals.md',
                     '### Symptom: row count silently drops after ingestion')
        reader = Session()
        reader.table('<table>', '<key>', [])
        with self.assertRaisesRegex(RuntimeError, 'table is empty'):
            self.run_cell(code, session=reader, DATABASE='DB', SCHEMA='SC')

    def test_unique_event_link_requires_then_accepts_specific_confirmation(self):
        code = block(REFERENCE / 'troubleshooting_signals.md',
                     "### Symptom: an event table's foreign key never repeats")
        reader = Session()
        reader.table('<event_table>', '<foreign_key>', ['a', 'b'])
        with self.assertRaisesRegex(RuntimeError, 'awaiting confirmation'):
            self.run_cell(code, session=reader, DATABASE='DB', SCHEMA='SC')
        confirmed = code.replace('CONFIRMED_UNIQUE_EVENT_LINKS = set()',
                                 "CONFIRMED_UNIQUE_EVENT_LINKS = {('<event_table>', '<foreign_key>')}")
        self.assertIn('2 non-null rows, 2 distinct', self.run_cell(
            confirmed, session=reader, DATABASE='DB', SCHEMA='SC'))

    def test_repeating_event_link_does_not_require_unique_link_confirmation(self):
        code = block(REFERENCE / 'troubleshooting_signals.md',
                     "### Symptom: an event table's foreign key never repeats")
        reader = Session()
        reader.table('<event_table>', '<foreign_key>', ['a', 'a'])
        self.assertNotIn('WARNING', self.run_cell(code, session=reader, DATABASE='DB', SCHEMA='SC'))


if __name__ == '__main__':
    unittest.main()
