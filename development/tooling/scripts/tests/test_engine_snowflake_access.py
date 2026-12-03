# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Verify native environment protection and explicit test-resource admission."""
import copy
import importlib
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]
DIRECTORY = ROOT / 'packages/clients/kumo-engine/test/snowflake_notebook'


@pytest.fixture
def environment_guard(monkeypatch):
    monkeypatch.syspath_prepend(str(DIRECTORY))
    guard = importlib.import_module('check_environment')
    environment = dict(
        can_admins_bypass=False, protection_rules=[
            dict(type='required_reviewers', prevent_self_review=True,
                 reviewers=[dict(type='Team', reviewer=dict(id=guard.TEAM_ID))])
        ], deployment_branch_policy=dict(protected_branches=False,
                                         custom_branch_policies=True))
    policies = dict(branch_policies=[dict(name='main', type='branch')])
    return guard, environment, policies


@pytest.mark.parametrize('admin_bypass', [False, True])
def test_maintainer_environment_is_accepted(environment_guard, admin_bypass):
    guard, environment, policies = environment_guard
    environment['can_admins_bypass'] = admin_bypass
    guard.validate(environment, policies)


@pytest.mark.parametrize(
    'change', ['reviewer', 'branch', 'no-reviewer', 'self-review'])
def test_unprotected_environment_is_rejected(environment_guard, change):
    guard, environment, policies = environment_guard
    environment['can_admins_bypass'] = True
    if change == 'reviewer':
        environment['protection_rules'][0]['reviewers'][0]['reviewer'][
            'id'] = 123
    elif change == 'no-reviewer':
        environment['protection_rules'] = []
    elif change == 'self-review':
        environment['protection_rules'][0]['prevent_self_review'] = False
    else:
        policies['branch_policies'][0]['name'] = 'untrusted'
    with pytest.raises(ValueError):
        guard.validate(environment, policies)


@pytest.fixture
def resources(monkeypatch):
    monkeypatch.syspath_prepend(str(DIRECTORY))
    return importlib.import_module('resources')


def test_live_resources_require_explicit_configuration(resources, monkeypatch):
    monkeypatch.delenv('SNOWFLAKE_TEST_CONFIG', raising=False)
    with pytest.raises(ValueError, match='required for live execution'):
        resources.require()


@pytest.mark.parametrize('field', [
    'database', 'warehouse', 'pool', 'stage', 'account', 'user', 'browser_user'
])
def test_configuration_cannot_select_nontest_resources(resources, monkeypatch,
                                                       field):
    value = copy.deepcopy(resources.expected())
    value[field] = 'production'
    monkeypatch.setenv('SNOWFLAKE_TEST_CONFIG', json.dumps(value))
    with pytest.raises(ValueError, match='dedicated test resources'):
        resources.require()


def test_changed_payload_requires_environment_config_update(
        resources, monkeypatch):
    value = resources.expected()
    value['manifests']['graph-assets.json'] = '0' * 64
    monkeypatch.setenv('SNOWFLAKE_TEST_CONFIG', json.dumps(value))
    with pytest.raises(ValueError, match='exact graph asset manifest'):
        resources.require()


def test_github_cannot_fall_back_to_local_keys(resources, monkeypatch):
    launch = importlib.import_module('launch')
    monkeypatch.setenv('SNOWFLAKE_TEST_CONFIG',
                       json.dumps(resources.expected()))
    monkeypatch.setenv('GITHUB_ACTIONS', 'true')
    monkeypatch.delenv('SNOWFLAKE_PRIVATE_KEY', raising=False)
    with pytest.raises(ValueError, match='environment RSA secrets'):
        launch.connection_parameters(Path('/not-a-key'))


def test_github_cannot_fall_back_to_local_browser_credentials(
        resources, monkeypatch):
    ui = importlib.import_module('ui')
    monkeypatch.setenv('GITHUB_ACTIONS', 'true')
    monkeypatch.delenv('SNOWFLAKE_UI_CREDENTIALS', raising=False)
    with pytest.raises(ui.UIBlocked, match='environment browser secret'):
        ui.credentials(Path('/not-a-credential-file'))


@pytest.mark.parametrize('entries', [
    [],
    [('main', 'branch'), ('feature/trial', 'branch')],
    [('main', 'branch'), ('main', 'branch')],
    [('main', 'tag')],
    [('*', 'branch')],
    [('feature/*', 'branch')],
    [('untrusted', 'branch')],
])
def test_unapproved_deployment_rules_are_rejected(environment_guard, entries):
    guard, environment, policies = environment_guard
    policies['branch_policies'] = [
        dict(name=name, type=kind) for name, kind in entries
    ]
    with pytest.raises(ValueError):
        guard.validate(environment, policies)


@pytest.mark.parametrize('environment_name',
                         ['snowflake-mlops-test', 'other-platform-test'])
@pytest.mark.parametrize(
    'ref,event,repository,allowed',
    [('refs/heads/main', 'workflow_dispatch', 'NVIDIA/kumo-engine', True),
     ('refs/heads/egu/mlops-platform-integration', 'workflow_dispatch',
      'NVIDIA/kumo-engine', False),
     ('refs/heads/untrusted', 'workflow_dispatch', 'NVIDIA/kumo-engine', False),
     ('refs/tags/main', 'workflow_dispatch', 'NVIDIA/kumo-engine', False),
     ('refs/heads/main', 'push', 'NVIDIA/kumo-engine', False),
     ('refs/heads/main', 'pull_request', 'NVIDIA/kumo-engine', False),
     ('refs/heads/main', 'workflow_dispatch', 'other/repository', False)])
def test_environment_guard_checks_main_before_api_access(
        environment_guard, monkeypatch, environment_name, ref, event,
        repository, allowed):
    import io

    guard, environment, policies = environment_guard
    monkeypatch.setenv('GITHUB_REPOSITORY', repository)
    monkeypatch.setenv('GITHUB_REF', ref)
    monkeypatch.setenv('GITHUB_EVENT_NAME', event)
    monkeypatch.setenv('GITHUB_TOKEN', 'synthetic-token')
    calls = []

    def get(request, timeout):
        calls.append(request.full_url)
        assert '/environments/' + environment_name in request.full_url
        return io.BytesIO(
            json.dumps(policies if 'deployment-branch-policies' in
                       request.full_url else environment).encode())

    monkeypatch.setattr(guard.urllib.request, 'urlopen', get)
    if allowed:
        if environment_name == guard.ENVIRONMENT:
            guard.main()
        else:
            guard.main(environment=environment_name,
                       branch='feature/platform-trial')
        assert len(calls) == 2
    else:
        with pytest.raises(SystemExit, match='manual dispatch'):
            if environment_name == guard.ENVIRONMENT:
                guard.main()
            else:
                guard.main(environment=environment_name,
                           branch='feature/platform-trial')
        assert calls == []


@pytest.mark.parametrize('case', [
    'match', 'foreign', 'missing', 'empty', 'extra', 'scalar', 'query-error',
    'close-error'
])
def test_sql_connection_checks_account_before_any_test_writes(
        resources, monkeypatch, case):
    import sys
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    launch = importlib.import_module('launch')
    target = resources.expected()
    monkeypatch.setenv('SNOWFLAKE_TEST_CONFIG', json.dumps(target))
    monkeypatch.setattr(launch, 'connection_parameters', lambda _: {})
    connection = MagicMock()
    cursor = connection.cursor.return_value.__enter__.return_value
    cursor.fetchone.return_value = {
        'match': (target['account_locator'], ),
        'foreign': ('PRIVATE_FOREIGN_ACCOUNT', ),
        'missing': None,
        'empty': (),
        'extra': (target['account_locator'], 'PRIVATE'),
        'scalar': target['account_locator'],
        'query-error': None,
        'close-error': None,
    }[case]
    if case == 'query-error':
        cursor.execute.side_effect = RuntimeError('PRIVATE credential response')
    if case == 'close-error':
        connection.close.side_effect = RuntimeError('PRIVATE close response')
    connector = SimpleNamespace(connect=lambda **_: connection)
    monkeypatch.setitem(sys.modules, 'snowflake',
                        SimpleNamespace(connector=connector))
    monkeypatch.setitem(sys.modules, 'snowflake.connector', connector)
    if case == 'match':
        assert launch.connect(None) is connection
        connection.close.assert_not_called()
    else:
        with pytest.raises(ValueError, match='Cannot verify') as error:
            launch.connect(None)
        assert 'PRIVATE' not in str(error.value)
        assert error.value.__suppress_context__
        connection.close.assert_called_once_with()
    cursor.execute.assert_called_once_with('SELECT CURRENT_ACCOUNT()')


def test_legacy_dependency_hashes_do_not_block_new_candidates(resources, monkeypatch):
    value = resources.expected()
    value['manifests'].update({'dependencies.json': 'a' * 64,
                               'dependency-asset.json': 'b' * 64})
    monkeypatch.setenv('SNOWFLAKE_TEST_CONFIG', json.dumps(value))
    assert resources.require() == resources.expected()


@pytest.mark.parametrize('selected', ['kumo', 'pytorch'])
def test_actions_dispatch_stages_bundled_pytorch_and_native_workload(tmp_path, selected):
    import os
    import subprocess
    import sys

    import yaml

    workflow = yaml.safe_load((ROOT / '.github/workflows/kumo-engine-snowflake-notebook.yml').read_text())
    steps = workflow['jobs']['engine-lifecycle']['steps']
    capture = tmp_path / 'commands.jsonl'
    python = tmp_path / 'python'
    python.write_text(f'#!{sys.executable}\n' +
                      'import json, os, sys\n' +
                      "with open(os.environ['CAPTURE'], 'a') as f: f.write(json.dumps(sys.argv[1:]) + '\\n')\n")
    python.chmod(0o755)
    for folder, files in {'snowflake-wheel': ['engine.whl']}.items():
        directory = tmp_path / folder
        directory.mkdir()
        for name in files:
            (directory / name).touch()
    env = dict(os.environ, WORKLOAD=selected, RUNNER_TEMP=str(tmp_path),
               GITHUB_ENV=str(tmp_path / 'environment'), GITHUB_SHA='a' * 40,
               GITHUB_RUN_ID='123', SNOWFLAKE_TEST_CANDIDATE=str(tmp_path / 'candidate.json'),
               PATH=f'{tmp_path}:{os.environ["PATH"]}', CAPTURE=str(capture))
    for title in ("Stage this dispatch's candidate", "Prepare this revision's notebook tests"):
        script = next(s['run'] for s in steps if s.get('name') == title)
        result = subprocess.run(['bash', '-e', '-c', script], env=env,
                                capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
    stage, prepare = [json.loads(line) for line in capture.read_text().splitlines()]
    if selected == 'pytorch':
        assert '--pytorch' in stage
        assert prepare[prepare.index('--workload') + 1].endswith('/wheel_mlops_pytorch_snowflake.py')
        assert prepare[prepare.index('--workload-helper') + 1].endswith('/wheel_mlops_pytorch.py')
    else:
        assert '--pytorch' not in stage
        assert '--workload' not in prepare


@pytest.mark.parametrize('platform,opt_in,outcome', [
    ('sagemaker', True, 'accepted'),
    ('sagemaker', False, 'rejected'),
    ('databricks', True, 'rejected'),
    ('snowflake', True, 'rejected'),
])
def test_only_sagemaker_byom_can_use_the_trial_branch(
        environment_guard, monkeypatch, platform, opt_in, outcome):
    import io

    guard, environment, policies = environment_guard
    policies['branch_policies'].append(
        dict(name=guard.SAGEMAKER_BYOM_BRANCH, type='branch'))
    monkeypatch.setenv('GITHUB_REPOSITORY', guard.REPOSITORY)
    monkeypatch.setenv('GITHUB_REF', 'refs/heads/' + guard.SAGEMAKER_BYOM_BRANCH)
    monkeypatch.setenv('GITHUB_EVENT_NAME', 'workflow_dispatch')
    monkeypatch.setenv('GITHUB_TOKEN', 'synthetic-token')
    requests = []

    def get(request, timeout):
        requests.append(request.full_url)
        result = policies if 'deployment-branch-policies' in request.full_url else environment
        return io.BytesIO(json.dumps(result).encode())

    monkeypatch.setattr(guard.urllib.request, 'urlopen', get)
    selected = dict(environment=platform + '-mlops-test', sagemaker_byom_trial=opt_in)
    if outcome == 'accepted':
        guard.main(**selected)
        assert len(requests) == 2
        environment['protection_rules'][0]['prevent_self_review'] = False
        with pytest.raises(ValueError, match='self-review'):
            guard.main(**selected)
        environment['protection_rules'][0]['prevent_self_review'] = True
        policies['branch_policies'].append(dict(name='feature/*', type='branch'))
        with pytest.raises(ValueError, match='wildcards'):
            guard.main(**selected)
    else:
        with pytest.raises(SystemExit, match='manual dispatch'):
            guard.main(**selected)
        assert not requests
