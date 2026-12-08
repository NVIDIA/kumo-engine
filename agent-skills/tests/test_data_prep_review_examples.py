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
import weakref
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
        weakref.finalize(self, self.db.close)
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

    def link_cell(self, accepted=None):
        code = block(SKILLS / 'hosts/snowflake-coco/runtime.md', '### 3.2 Link check')
        if accepted is not None:
            self.assertIn('ACCEPTED_LINK_COUNTS = {}', code)
            code = code.replace('ACCEPTED_LINK_COUNTS = {}', f'ACCEPTED_LINK_COUNTS = {accepted!r}')
        return code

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

    def test_partial_link_reports_unmatched_and_null_after_specific_approval(self):
        link = ('<child>', '<fk>', '<parent>', '<pk>')
        out = self.run_cell(self.link_cell({link: (2, 1)}), **self.link_env(['a', 'x', None], ['a']))
        self.assertIn('1 of 2 non-null rows matched (50.0%)', out)
        self.assertIn('1 unmatched rows, 1 distinct unmatched values; 1 null', out)

    def test_snowflake_sixty_percent_link_requires_exact_count_approval(self):
        link = ('<child>', '<fk>', '<parent>', '<pk>')
        child = ['a'] * 60 + ['x'] * 40
        for approved in [{}, {link: (100, 59)}, {link: (101, 60)},
                         {('other', '<fk>', '<parent>', '<pk>'): (100, 60)}]:
            with self.subTest(approved=approved):
                with self.assertRaisesRegex(RuntimeError, 'unreviewed counts.*stopped before snapshot'):
                    self.run_cell(self.link_cell(approved), **self.link_env(child, ['a']))
        self.assertIn('60 of 100 non-null rows matched (60.0%)', self.run_cell(
            self.link_cell({link: (100, 60)}), **self.link_env(child, ['a'])))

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

    def snapshot_cells(self):
        for heading in ['## 7. Snapshot, training and prediction tables',
                        '## 10. Complete verified example']:
            example = block(REFERENCE / 'kumo_finetuning_sdk.md', heading)
            yield heading, 'DATA_WARNINGS =' + example.split('\nDATA_WARNINGS =', 1)[1].split(
                'training_table =', 1)[0]

    def run_snapshot(self, cell, messages, accepted, should_stop=False, *, reused=False,
                     completion=True, event_id='build-1', links=True):
        trained = []

        def snapshot(*, callbacks):
            for message in messages:
                warnings.warn(message)
            if completion:
                event = SimpleNamespace(name='snapshot_ended',
                                        params={'snapshot_id': event_id, 'reused': reused})
                for callback in callbacks:
                    callback(event)
            return SimpleNamespace(id='build-1')

        graph = SimpleNamespace(snapshot=snapshot, edges=[object()] if links else [])
        env = dict(warnings=warnings, graph=graph,
                   ACCEPTED_DATA_WARNINGS=accepted, DATA_LOSS_ACCEPTED=True,
                   reached_training=lambda: trained.append(True))
        if should_stop:
            with self.assertRaisesRegex(RuntimeError, 'stopped before training') as caught:
                self.run_cell(cell + '\nreached_training()', **env)
            self.assertFalse(trained)
            return str(caught.exception)
        out = self.run_cell(cell + '\nreached_training()', **env)
        self.assertEqual(trained, [True])
        for message in messages:
            self.assertIn(message, out)
        return out

    def test_snapshot_guards_clean_warning_and_accepted_paths(self):
        message = 'Snapshot contains 2 duplicate primary-key row(s) for orders.id'
        for heading, cell in self.snapshot_cells():
            for messages, accepted in [([], set()), (['unrelated warning'], set()),
                                       ([message], {message})]:
                with self.subTest(section=heading, messages=messages, accepted=accepted):
                    self.run_snapshot(cell, messages, accepted)

    def test_snapshot_stops_on_each_data_warning(self):
        for heading, cell in self.snapshot_cells():
            for message in ['duplicate primary-key', 'null or invalid primary key',
                            'invalid values found', 'non-null rows']:
                with self.subTest(section=heading, message=message):
                    self.run_snapshot(cell, [message], set(), should_stop=True)

    def test_new_or_changed_warning_requires_new_approval(self):
        approved = 'Snapshot dropped 5 row(s) with a null or invalid primary key in customers.id'
        changed_count = approved.replace('5 row(s)', '500 row(s)')
        changed_table = approved.replace('customers.id', 'orders.id')
        new_warning = 'Snapshot contains 3 duplicate primary-key row(s) for orders.id'
        for heading, cell in self.snapshot_cells():
            for message in [changed_count, changed_table, new_warning]:
                with self.subTest(section=heading, message=message):
                    error = self.run_snapshot(cell, [approved, message], {approved}, should_stop=True)
                    self.assertIn(message, error)
                    self.assertNotIn(approved, error)
                    self.run_snapshot(cell, [approved, message], {approved, message})

    def test_reused_snapshot_is_not_approved_by_live_counts_or_warning_acceptance(self):
        # Live view: 100/100 match. The cached build can still be the older 90/100 build.
        # This live probe passes, and that is deliberately insufficient to approve reuse.
        self.assertIn('100 of 100 non-null rows matched', self.run_cell(
            self.link_cell(), **self.link_env(['a'] * 100, ['a'])))
        approved_warning = 'Snapshot contains 2 duplicate primary-key row(s) for orders.id'
        for heading, cell in self.snapshot_cells():
            for messages, accepted in [([], set()), ([approved_warning], {approved_warning})]:
                with self.subTest(section=heading, accepted=accepted):
                    error = self.run_snapshot(cell, messages, accepted, should_stop=True, reused=True)
                    self.assertIn('reused or unverified snapshot build', error)

    def test_missing_or_wrong_snapshot_completion_evidence_stops(self):
        for heading, cell in self.snapshot_cells():
            for evidence in [dict(completion=False), dict(event_id='older-build'), dict(reused=None)]:
                with self.subTest(section=heading, evidence=evidence):
                    self.run_snapshot(cell, [], set(), should_stop=True, **evidence)

    def test_linkless_snapshot_does_not_require_link_count_evidence(self):
        for heading, cell in self.snapshot_cells():
            with self.subTest(section=heading):
                self.run_snapshot(cell, [], set(), reused=True, links=False)

    def test_snapshot_guard_uses_the_sdk_completion_event_contract(self):
        graph_source = (SKILLS.parents[1] / 'packages/kumo-engine/kumo/engine/graph.py').read_text()
        self.assertIn("events.emit('snapshot_ended', params={", graph_source)
        self.assertIn("'snapshot_id': snapshot_id, 'reused': existing is not None", graph_source)
        for _, cell in self.snapshot_cells():
            self.assertIn('snapshot = graph.snapshot(callbacks=[snapshot_events.append])', cell)

    def test_confirmed_history_selection_examples_carry_explicit_columns(self):
        path = REFERENCE / 'graph_construction.md'
        cases = [
            ('#### History present: confirmed exclusion', ['customer_id', 'created_at']),
            ('#### History absent: flag-only confirmed selection',
             ['customer_id', 'created_at', 'current_status']),
        ]
        for heading, expected in cases:
            with self.subTest(case=heading):
                tables = []

                def construct(source, columns, **kwargs):
                    tables.append((source, columns, kwargs))
                    return object()

                self.run_cell(block(path, heading),
                              kumo=SimpleNamespace(Table=SimpleNamespace(from_source_table=construct)),
                              connector={'customers': 'confirmed source'})
                self.assertEqual(tables, [('confirmed source', expected, {
                    'primary_key': 'customer_id', 'time_column': 'created_at'})])

    def test_link_source_exclusion_stops_before_generation_without_mutating_graph(self):
        code = block(REFERENCE / 'graph_construction.md',
                     '#### Link-source exclusion check at the proposal gate')
        namespace = {}
        exec(compile(code, '<proposal metadata guard>', 'exec'), namespace)
        for column in ['current_status', 'future_amount']:
            with self.subTest(proposed_exclusion=column):
                columns = {'customers': ['customer_id', column]}
                links = [('customers', column, 'parent', 'parent_id')]
                exclusions = {'customers': [column]}
                with self.assertRaisesRegex(RuntimeError, 'stop for a user graph/query decision'):
                    namespace['link_safe_columns'](columns, exclusions, links)
                self.assertEqual(columns, {'customers': ['customer_id', column]})
                self.assertEqual(links, [('customers', column, 'parent', 'parent_id')])
                self.assertEqual(exclusions, {'customers': [column]})

    def test_ordinary_exclusion_preserves_confirmed_link_source(self):
        code = block(REFERENCE / 'graph_construction.md',
                     '#### Link-source exclusion check at the proposal gate')
        namespace = {}
        exec(compile(code, '<proposal metadata guard>', 'exec'), namespace)
        columns = {'customers': ['customer_id', 'current_status', 'created_at']}
        links = [('customers', 'customer_id', 'parent', 'parent_id')]
        selected = namespace['link_safe_columns'](columns, {'customers': ['current_status']}, links)
        self.assertEqual(selected, {'customers': ['customer_id', 'created_at']})
        self.assertEqual(columns['customers'], ['customer_id', 'current_status', 'created_at'])
        self.assertEqual(links, [('customers', 'customer_id', 'parent', 'parent_id')])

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

    def run_link_counts(self, non_null, matched, approved):
        code = block(REFERENCE / 'troubleshooting_signals.md',
                     '### Symptom: an edge is declared but the model learns nothing from it')
        self.assertIn('ACCEPTED_LINK_COUNTS = {}', code)
        code = code.replace('ACCEPTED_LINK_COUNTS = {}', f'ACCEPTED_LINK_COUNTS = {approved!r}')
        reader = Session()
        reader.table('<src_table>', '<fkey>', ['a'] * matched + ['x'] * (non_null - matched))
        reader.table('<dst_table>', '<pkey>', ['a'])
        return self.run_cell(code, session=reader, DATABASE='DB', SCHEMA='SC')

    def test_unchanged_approved_counts_can_continue(self):
        link = ('<src_table>', '<fkey>', '<dst_table>', '<pkey>')
        for counts in [(3, 1), (101, 1), (3, 2)]:
            with self.subTest(counts=counts):
                self.assertIn(f'{counts[1]} of {counts[0]} rows match',
                              self.run_link_counts(*counts, {link: counts}))

    def test_changed_counts_require_new_approval(self):
        link = ('<src_table>', '<fkey>', '<dst_table>', '<pkey>')
        # Two of three unmatched must not approve 100 of 101 unmatched (or changed matched counts).
        for counts in [(101, 1), (3, 2), (4, 2), (3, 3)]:
            with self.subTest(counts=counts):
                with self.assertRaisesRegex(RuntimeError, 'review and approve these counts'):
                    self.run_link_counts(*counts, {link: (3, 1)})

    def test_missing_or_other_link_approval_stops_even_above_half_coverage(self):
        other = ('other_table', '<fkey>', '<dst_table>', '<pkey>')
        for approved in [{}, {other: (3, 1)}]:
            for counts in [(3, 1), (3, 2)]:
                with self.subTest(approved=approved, counts=counts):
                    with self.assertRaisesRegex(RuntimeError, 'review and approve these counts'):
                        self.run_link_counts(*counts, approved)

    def test_fully_matched_unapproved_link_does_not_need_loss_acceptance(self):
        self.assertIn('3 of 3 rows match', self.run_link_counts(3, 3, {}))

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
        link = ('<event_table>', '<foreign_key>', '<parent_table>', '<parent_key>')
        confirmed = code.replace('CONFIRMED_UNIQUE_EVENT_LINKS = set()',
                                 f'CONFIRMED_UNIQUE_EVENT_LINKS = {{{link!r}}}')
        self.assertIn('2 non-null rows, 2 distinct', self.run_cell(
            confirmed, session=reader, DATABASE='DB', SCHEMA='SC'))

    def test_event_link_parent_or_key_change_requires_new_confirmation(self):
        code = block(REFERENCE / 'troubleshooting_signals.md',
                     "### Symptom: an event table's foreign key never repeats")
        original = ('<event_table>', '<foreign_key>', '<parent_table>', '<parent_key>')
        approved = code.replace('CONFIRMED_UNIQUE_EVENT_LINKS = set()',
                                f'CONFIRMED_UNIQUE_EVENT_LINKS = {{{original!r}}}')
        reader = Session()
        reader.table('<event_table>', '<foreign_key>', ['a', 'b'])
        for replacement in [original[:2] + ('other_parent', original[3]),
                            original[:3] + ('other_key',)]:
            with self.subTest(relationship=replacement):
                changed = approved.replace(f'EVENT_LINKS = [{original!r}]',
                                           f'EVENT_LINKS = [{replacement!r}]')
                self.assertNotEqual(changed, approved)
                with self.assertRaisesRegex(RuntimeError, 'awaiting confirmation'):
                    self.run_cell(changed, session=reader, DATABASE='DB', SCHEMA='SC')
                renewed = changed.replace(f'CONFIRMED_UNIQUE_EVENT_LINKS = {{{original!r}}}',
                                          f'CONFIRMED_UNIQUE_EVENT_LINKS = {{{replacement!r}}}')
                self.assertIn('2 non-null rows, 2 distinct', self.run_cell(
                    renewed, session=reader, DATABASE='DB', SCHEMA='SC'))

    def test_old_source_column_only_confirmation_does_not_approve_relationship(self):
        code = block(REFERENCE / 'troubleshooting_signals.md',
                     "### Symptom: an event table's foreign key never repeats")
        code = code.replace('CONFIRMED_UNIQUE_EVENT_LINKS = set()',
                            "CONFIRMED_UNIQUE_EVENT_LINKS = {('<event_table>', '<foreign_key>')}")
        reader = Session()
        reader.table('<event_table>', '<foreign_key>', ['a', 'b'])
        with self.assertRaisesRegex(RuntimeError, 'awaiting confirmation'):
            self.run_cell(code, session=reader, DATABASE='DB', SCHEMA='SC')

    def test_repeating_event_link_does_not_require_unique_link_confirmation(self):
        code = block(REFERENCE / 'troubleshooting_signals.md',
                     "### Symptom: an event table's foreign key never repeats")
        reader = Session()
        reader.table('<event_table>', '<foreign_key>', ['a', 'a'])
        self.assertNotIn('WARNING', self.run_cell(code, session=reader, DATABASE='DB', SCHEMA='SC'))


if __name__ == '__main__':
    unittest.main()
