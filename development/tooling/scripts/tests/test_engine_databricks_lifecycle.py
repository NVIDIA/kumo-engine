# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Offline identity/evidence guards; live notebook execution is qualified separately."""
import base64
import importlib
import json
from pathlib import Path
from urllib.parse import quote

import pytest

ROOT = Path(__file__).resolve().parents[4]
DIRECTORY = ROOT / 'packages/clients/kumo-engine/test/databricks_notebook'


@pytest.fixture
def runner(monkeypatch):
    monkeypatch.syspath_prepend(str(DIRECTORY))
    monkeypatch.syspath_prepend(str(DIRECTORY.parent))
    return importlib.import_module('databricks_notebook.lifecycle_notebook')


def passed_report():
    return dict(
        package_environment='native', identity='test-principal', wheel_sha256='a' * 64,
        lifecycle_status='blocked', pip_check_returncode=0,
        environment=dict(sha256='a' * 64),
        native_imports=dict(pytorch='kumo.pytorch', transformers='4.51.3'),
        phases={
            n:
            dict(
                status='passed', returncode=0,
                environment=dict(sha256='a' * 64), platform=dict(placement=dict(
                    context='databricks', user='test-principal')))
            for n in ('fit', 'score', 'evaluate', 'negative')
        }, required_gaps={'native_ui': dict(status='blocked')})


def test_engine_success_preserves_full_qualification_gap(runner):
    result = runner.engine_verdict(passed_report())
    assert result['engine_checks'] == 'passed'
    assert result['full_qualification'] == 'incomplete'
    assert result['remaining_requirements']['native_ui']['status'] == 'blocked'


@pytest.mark.parametrize(
    'field', ['identity', 'wheel', 'context', 'pip', 'native_imports'])
def test_passed_phase_requires_real_admission_evidence(runner, field):
    report = passed_report()
    phase = report['phases']['fit']
    if field == 'identity':
        phase['platform']['placement']['user'] = 'another-identity'
    elif field == 'context':
        phase['platform']['placement']['context'] = 'client'
    elif field == 'wheel':
        phase['environment']['sha256'] = 'b' * 64
    elif field == 'pip':
        report['pip_check_returncode'] = 1
    else:
        del report['native_imports']
    with pytest.raises(ValueError):
        runner.engine_verdict(report)


def test_databricks_verdict_requires_explicit_package_environment(runner):
    report = passed_report()
    del report['package_environment']
    with pytest.raises(ValueError, match='lacks its package environment'):
        runner.engine_verdict(report)


def test_isolated_databricks_reports_do_not_require_bundled_transformers(runner):
    report = passed_report()
    report['package_environment'] = 'isolated'
    del report['native_imports']
    assert runner.engine_verdict(report)['engine_checks'] == 'passed'


def test_permission_block_does_not_qualify_all_engine_checks(runner):
    report = passed_report()
    report['phases']['negative'] = dict(status='blocked')
    result = runner.engine_verdict(report)
    assert result['positive_lifecycle'] == 'passed'
    assert result['engine_checks'] == 'incomplete'


@pytest.fixture
def evidence(runner, tmp_path):
    spec = dict(
        attempt='a' * 12, source_commit='b' * 40, package_environment='native',
        candidate=dict(wheel_sha256='c' * 64, wheel_file='candidate.whl'),
        assets={'candidate.whl': dict(path='/Volumes/test/candidate.whl'),
                'wheel_mlops_lifecycle.py': dict(
                    path='/Volumes/test/wheel_mlops_lifecycle.py', sha256='e' * 64)}, test_sources={}, expected_user='test-principal',
        output='/Volumes/kumo_test_catalogue/kumo_test/test_stage/test-only',
        notebook_path='/Shared/test-only')
    report = dict(status='blocked', attempt=spec['attempt'],
                  package_environment=spec['package_environment'],
                  source_commit=spec['source_commit'],
                  wheel_sha256=spec['candidate']['wheel_sha256'],
                  payload=spec['assets'], test_sources={},
                  notebook_path=spec['notebook_path'],
                  identity='test-principal', execution_id='d' * 12)
    content = json.dumps(report).encode()
    receipt = dict(attempt=spec['attempt'], source_commit=spec['source_commit'],
                   output=spec['output'], execution_id=report['execution_id'],
                   files={'lifecycle-result.json': runner.digest(content)})
    submitted = runner.notebook(spec)
    commands = [
        dict(command=''.join(c['source']), state='finished',
             results=dict(data=[])) for c in submitted['cells']
    ]
    commands[-1]['results']['data'] = [
        dict(type='ansi',
             data='KUMO_DATABRICKS_LIFECYCLE_RECEIPT=' + json.dumps(receipt))
    ]
    return runner, spec, report, receipt, content, submitted, commands, tmp_path


def collect(evidence):
    runner, spec, report, receipt, content, submitted, commands, root = evidence
    encoded = base64.b64encode(
        quote(json.dumps(dict(commands=commands))).encode()).decode()
    export = dict(views=[
        dict(
            type='NOTEBOOK',
            content="<script>var __DATABRICKS_NOTEBOOK_MODEL = '" + encoded +
            "';</script>")
    ])

    class Client:
        def api(self, path, **kwargs):
            if '/runs/export?' in path:
                return export
            assert path == '/api/2.0/fs/files' + spec[
                'output'] + '/lifecycle-result.json'
            return content

    return runner.collect(
        Client(),
        dict(
            state=dict(result_state='SUCCESS'), tasks=[
                dict(task_key='graph_notebook', run_id=1,
                     state=dict(result_state='SUCCESS'))
            ]), spec, submitted, root)


def test_retained_lifecycle_is_bound_to_actual_export_and_hashes(evidence):
    assert collect(evidence)['execution_id'] == 'd' * 12


def test_lifecycle_download_cannot_substitute_another_report(evidence):
    mutated = list(evidence)
    mutated[4] = b'changed bytes'
    with pytest.raises(ValueError, match='checksum mismatch'):
        collect(mutated)


def test_unrelated_cell_source_is_rejected(evidence):
    evidence[6][-1]['command'] = 'print("unrelated")'
    with pytest.raises(ValueError, match='submitted execution'):
        collect(evidence)


def test_nonzero_worker_exit_cannot_be_qualified_from_a_passed_receipt(runner):
    report = passed_report()
    report['phases']['negative']['returncode'] = 1
    with pytest.raises(ValueError, match='worker exit code'):
        runner.engine_verdict(report)


def test_dirty_lifecycle_source_is_rejected_before_auth_or_cloud_calls(
        runner, tmp_path, monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setattr(
        runner.subprocess, 'check_output', lambda command, **kwargs: 'a' * 40
        if 'rev-parse' in command else b'different committed source')
    monkeypatch.setattr(
        runner, 'Client',
        lambda config: pytest.fail('No cloud client should be constructed'))
    with pytest.raises(ValueError,
                       match='Commit the exact lifecycle test inputs'):
        runner.execute(SimpleNamespace(cluster_id='0101-010101-test'), tmp_path)


def test_notebook_installs_pytorch_before_running_the_committed_kernel(
        evidence, monkeypatch):
    runner, spec, *_ = evidence

    def no_read(path, *args, **kwargs):
        raise AssertionError(
            'Frozen notebook construction must not reread working source')

    monkeypatch.setattr(Path, 'read_text', no_read)
    value = runner.notebook(spec,
                            kernel_source='COMMITTED_KERNEL_SENTINEL = True')
    verify, install, restart, code = [
        ''.join(cell['source']) for cell in value['cells']
    ]
    assert spec['candidate']['wheel_sha256'] in verify
    assert 'pip-check-before.log' in verify
    assert install.startswith('%pip install ')
    assert ('kumo-engine[databricks,mlflow,s3,pytorch] @ '
            'file:///Volumes/test/candidate.whl#sha256='
            + spec['candidate']['wheel_sha256']) in install
    assert restart == 'dbutils.library.restartPython()'
    assert 'COMMITTED_KERNEL_SENTINEL = True' in code

    custom_wheel = 'customer-1.0-py3-none-any.whl'
    custom_spec = dict(spec, workload={'wheels': [custom_wheel]},
                       assets=dict(spec['assets']))
    custom_spec['assets'][custom_wheel] = dict(
        path='/Volumes/test/' + custom_wheel, sha256='f' * 64)
    custom = runner.notebook(custom_spec, kernel_source='pass')
    assert ('file:///Volumes/test/' + custom_wheel + '#sha256=' + 'f' * 64
            in ''.join(custom['cells'][1]['source']))

    isolated = runner.notebook(dict(spec, package_environment='isolated'),
                               kernel_source='COMMITTED_KERNEL_SENTINEL = True')
    assert len(isolated['cells']) == 2
    isolated_code = ''.join(isolated['cells'][-1]['source'])
    assert 'COMMITTED_KERNEL_SENTINEL = True' in isolated_code
    assert 'restartPython' not in isolated_code
    assert '%pip' not in isolated_code


@pytest.mark.parametrize('http', [403, 404])
def test_denied_volume_setup_is_not_permission_denial_evidence(runner, http):
    class Client:
        def api(self, path):
            raise RuntimeError(f'Databricks API HTTP {http}')

    result = runner.denied_storage(Client(), runner.configuration())
    assert result['status'] == 'blocked'
    assert 'artifact_root' not in result
    assert result['reason']


def test_empty_readable_denied_volume_is_admitted_for_the_real_probe(runner):
    calls = []

    class Client:
        def api(self, path):
            calls.append(path)
            if '/unity-catalog/' in path:
                return dict(full_name='kumo_test_denied.kumo_test.test_denied')
            return dict(contents=[])

    result = runner.denied_storage(Client(), runner.configuration())
    assert result['status'] == 'ready'
    assert calls[-1] == (
        '/api/2.0/fs/directories/Volumes/kumo_test_denied/kumo_test/test_denied'
    )
    assert result['artifact_root'].endswith(
        '/test_denied/mlops-validation/lifecycle')


def test_denied_volume_preflight_does_not_hide_service_failures(runner):
    class Client:
        def api(self, path):
            raise RuntimeError('Databricks API HTTP 500')

    with pytest.raises(RuntimeError, match='HTTP 500'):
        runner.denied_storage(Client(), runner.configuration())


def test_denied_volume_metadata_cannot_substitute_another_resource(runner):
    class Client:
        def api(self, path):
            return dict(full_name='another.schema.volume')

    with pytest.raises(ValueError, match='another Volume'):
        runner.denied_storage(Client(), runner.configuration())


def test_denied_storage_setup_cannot_be_substituted_in_collected_report(
        evidence):
    runner, spec, report, receipt, content, submitted, commands, root = evidence
    report['denied_storage'] = dict(status='ready', volume='/another/volume')
    content = json.dumps(report).encode()
    receipt['files']['lifecycle-result.json'] = runner.digest(content)
    commands[-1]['results']['data'][0]['data'] = (
        'KUMO_DATABRICKS_LIFECYCLE_RECEIPT=' + json.dumps(receipt))
    mutated = (runner, spec, report, receipt, content, submitted, commands,
               root)
    with pytest.raises(ValueError, match='identity differs'):
        collect(mutated)


@pytest.mark.parametrize('failure,package_environment', [
    ('runtime_import', 'native'), ('worker_crash', 'native'),
    ('scratch_cleanup', 'native'), ('worker_crash', 'isolated')
])
def test_worker_crash_retains_and_redacts_phase_log(
        monkeypatch, tmp_path, failure, package_environment):
    import hashlib
    import importlib.metadata
    import subprocess
    import sys
    import tempfile
    from types import SimpleNamespace
    monkeypatch.syspath_prepend(str(DIRECTORY))
    kernel = importlib.import_module('lifecycle_kernel')
    runtime = tmp_path / 'runtime'
    runtime.mkdir()
    notebook_site = tmp_path / 'notebook-site'
    monkeypatch.setattr(
        importlib.metadata, 'distribution',
        lambda name: SimpleNamespace(locate_file=lambda _: notebook_site))
    monkeypatch.setattr(tempfile, 'mkdtemp', lambda **kwargs: str(runtime))
    monkeypatch.setenv('DATABRICKS_RUNTIME_VERSION', 'test-runtime')
    monkeypatch.setattr(tempfile, 'gettempdir', lambda: str(tmp_path))
    if package_environment == 'native':
        baseline = tmp_path / ('kumo-databricks-pip-' + 'a' * 12)
        baseline.mkdir()
        (baseline / 'pip-check-before.log').write_text('No broken requirements found.')

    def run(command, *, env, **kwargs):
        assert 'DATABRICKS_TOKEN' not in env
        if package_environment == 'native':
            assert env['PYTHONPATH'] == str(notebook_site)
        else:
            assert command[1] == '-I'
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(subprocess, 'run', run)
    transformers = (None if failure == 'runtime_import' else SimpleNamespace(
        __version__='4.51.3'))
    monkeypatch.setitem(sys.modules, 'transformers', transformers)
    pytorch = SimpleNamespace(__name__='kumo.pytorch')
    monkeypatch.setitem(sys.modules, 'kumo', SimpleNamespace(pytorch=pytorch))
    monkeypatch.setitem(sys.modules, 'kumo.pytorch', pytorch)
    workspace = SimpleNamespace(
        current_user=SimpleNamespace(
            me=lambda: SimpleNamespace(user_name='test-user')),
        config=SimpleNamespace(
            host='https://test.cloud.databricks.com', authenticate=lambda:
            {'Authorization': 'Bearer test-runtime-token'}))
    monkeypatch.setitem(sys.modules, 'databricks.sdk',
                        SimpleNamespace(WorkspaceClient=lambda: workspace))
    context = SimpleNamespace(
        notebookPath=lambda: SimpleNamespace(get=lambda: '/Shared/test'))
    utils = SimpleNamespace(
        notebook=lambda: SimpleNamespace(getContext=lambda: context))
    dbutils = SimpleNamespace(notebook=SimpleNamespace(
        entry_point=SimpleNamespace(getDbutils=lambda: utils)))
    source = tmp_path / 'wheel_mlops_lifecycle.py'
    source.write_text('''import json
from pathlib import Path

def capture_pip_check(python, flag, log, *, env):
    assert 'DATABRICKS_TOKEN' not in env
    log.write_text('No broken requirements found.')
    return 0

def pip_conflicts(log, *, baseline, platform):
    if WORKER_FLAG == '-Ps':
        assert baseline.is_file()
    return []

def check_install(wheel, expected_version, *, managed):
    assert managed
    return {}

def execute(command, root, log, timeout, env=None):
    if '--execute-platform' in command:
        assert command[1] == WORKER_FLAG
        if WORKER_FLAG == '-Ps':
            assert env['PYTHONPATH'] == NOTEBOOK_SITE
        else:
            assert command[0].endswith('/venv/bin/python')
        output = Path(command[command.index('--output-dir') + 1])
        output.mkdir()
        (output / 'fit.log').write_text('native worker crash: ' + env['DATABRICKS_TOKEN'])
        FAILURE_ACTION
    return 0
'''.replace('WORKER_FLAG',
            repr('-Ps' if package_environment == 'native' else '-I')).replace(
        'NOTEBOOK_SITE', repr(str(notebook_site))).replace(
        'FAILURE_ACTION', "raise RuntimeError('Worker produced no receipt')"
        if failure == 'worker_crash' else
        "(output / 'summary.json').write_text(json.dumps(dict(status='failed', "
        "error='Cannot remove producer scratch', phases={name: dict(status='passed', "
        "returncode=0) for name in ('fit', 'score', 'evaluate', 'negative')})))"
    ))
    wheel = tmp_path / 'candidate.whl'
    wheel.write_bytes(b'wheel')
    assets = {
        p.name:
        dict(path=str(p), size=p.stat().st_size,
             sha256=hashlib.sha256(p.read_bytes()).hexdigest())
        for p in (source, wheel)
    }
    output = tmp_path / 'output'
    kernel.execute(
        dict(
            attempt='a' * 12, source_commit='b' * 40,
            package_environment=package_environment,
            candidate=dict(wheel_file=wheel.name,
                           wheel_sha256=assets[wheel.name]['sha256'],
                           expected_version='1.0'),
            notebook_path='/Shared/test', assets=assets, test_sources={},
            expected_user='test-user', cluster_id='0101-010101-test',
            artifact_root='/Volumes/test/models', experiment='test',
            output=str(output)), dbutils)
    report = json.loads((output / 'lifecycle-result.json').read_text())
    assert report['status'] == 'failed'
    assert report['package_environment'] == package_environment
    if failure == 'runtime_import':
        assert 'import of transformers halted' in report['error']
        assert not (output / 'fit.log').exists()
        return
    if failure == 'worker_crash':
        assert 'Worker produced no receipt' in report['error']
    else:
        assert report['lifecycle_status'] == 'failed'
        assert report['engine_checks'] == 'incomplete'
        with pytest.raises(ValueError, match='Lifecycle harness failed'):
            importlib.import_module(
                'databricks_notebook.lifecycle_notebook').engine_verdict(report)
    assert (output / 'fit.log').read_text() == 'native worker crash: [REDACTED]'


def test_lifecycle_uses_mounted_files_but_keeps_native_tracking_registry(
        runner, monkeypatch):
    import sys
    from types import SimpleNamespace

    module = importlib.import_module('wheel_mlops_platform')
    config = json.loads(
        (ROOT / 'packages/clients/kumo-engine/test/mlops_platforms/databricks.json'
         ).read_text())
    profile = module.Mlflow(config, 'a' * 12)
    native = object()
    profile.connector = native
    monkeypatch.setattr(profile, 'placement', lambda: {})
    kumo = SimpleNamespace(
        MLOps=lambda root, **kwargs: dict(root=root, **kwargs),
        ModelRegistryLocation=lambda name: name)
    monkeypatch.setitem(sys.modules, 'kumo.engine', kumo)
    monkeypatch.setitem(sys.modules, 'kumo', SimpleNamespace(engine=kumo))
    monkeypatch.setitem(
        sys.modules, 'mlflow',
        SimpleNamespace(set_tracking_uri=lambda uri: None,
                        set_registry_uri=lambda uri: None))
    monkeypatch.setitem(
        sys.modules, 'kumo.engine.integrations.mlflow',
        SimpleNamespace(
            MlflowTracking=lambda experiment, **kwargs: kwargs['target']))
    cfg = profile.settings(register=True)
    assert cfg['root'] == profile.artifact_root
    assert isinstance(cfg['root'], str)
    assert cfg['tracking'] is native
    assert cfg['registry'] == profile.model


@pytest.mark.parametrize('status', ['failed', None, 'unknown'])
def test_passed_phases_cannot_hide_a_harness_failure(runner, status):
    report = passed_report()
    report['lifecycle_status'] = status
    with pytest.raises(ValueError, match='Lifecycle harness failed'):
        runner.engine_verdict(report)


@pytest.mark.parametrize('prerequisite', ['passed', 'blocked'])
def test_customer_workload_verdict_uses_its_own_phases(runner, prerequisite):
    report = passed_report()
    sample = report['phases']['fit']
    report['workload'] = dict(sha256='c' * 64, phases=['train', 'reload'])
    report['phases'] = {
        name: dict(sample, workload=dict(sha256='c' * 64))
        for name in ('train', 'reload', 'platform-prerequisite')
    }
    report['phases']['platform-prerequisite']['status'] = prerequisite
    result = runner.engine_verdict(report)
    assert result['positive_lifecycle'] == 'passed'
    assert result['engine_checks'] == ('passed' if prerequisite == 'passed' else
                                       'incomplete')
    report['phases']['reload']['workload']['sha256'] = 'd' * 64
    with pytest.raises(ValueError, match='selected workload hash'):
        runner.engine_verdict(report)


@pytest.mark.parametrize('changed', [False, True])
def test_workload_dependency_cannot_replace_candidate_bytes(
        runner, tmp_path, changed):
    import zipfile
    engine = tmp_path / 'engine.whl'
    dependency = tmp_path / 'diskgraph.whl'
    with zipfile.ZipFile(engine, 'w') as archive:
        archive.writestr('diskgraph/_c.abi3.so', b'native candidate')
    with zipfile.ZipFile(dependency, 'w') as archive:
        archive.writestr('diskgraph/_c.abi3.so',
                         b'another native' if changed else b'native candidate')
        archive.writestr('diskgraph.dist-info/METADATA', b'Name: diskgraph')
    if changed:
        with pytest.raises(ValueError, match='replaces candidate bytes'):
            runner.check_workload_wheels(engine, [dependency])
    else:
        runner.check_workload_wheels(engine, [dependency])


@pytest.mark.parametrize('scheme', ['purelib', 'platlib'])
def test_relocated_workload_dependency_cannot_replace_candidate(
        runner, tmp_path, scheme):
    import zipfile
    engine, dependency = tmp_path / 'engine.whl', tmp_path / 'dependency.whl'
    with zipfile.ZipFile(engine, 'w') as archive:
        archive.writestr('kumo/engine/trainer.py', b'candidate')
    with zipfile.ZipFile(dependency, 'w') as archive:
        archive.writestr(f'dependency-1.data/{scheme}/kumo/engine/trainer.py',
                         b'other build')
    with pytest.raises(ValueError, match='replaces candidate bytes'):
        runner.check_workload_wheels(engine, [dependency])


def test_workload_wheels_cannot_replace_each_other(runner, tmp_path):
    import zipfile
    engine, first, second = [
        tmp_path / (name + '.whl') for name in ('engine', 'first', 'second')
    ]
    with zipfile.ZipFile(engine, 'w') as archive:
        archive.writestr('kumo/engine/__init__.py', b'engine')
    with zipfile.ZipFile(first, 'w') as archive:
        archive.writestr('customer_model/__init__.py', b'first build')
    with zipfile.ZipFile(second, 'w') as archive:
        archive.writestr('second-1.data/purelib/customer_model/__init__.py',
                         b'second build')
    with pytest.raises(ValueError, match='another dependency'):
        runner.check_workload_wheels(engine, [first, second])


@pytest.mark.parametrize('name', [
    'pkg-1.data/data/lib/python3.12/site-packages/kumo/engine/trainer.py',
    '../kumo/engine/trainer.py',
    '/kumo/engine/trainer.py',
])
def test_unmappable_dependency_install_paths_are_rejected(
        runner, tmp_path, name):
    import zipfile
    wheel = tmp_path / 'dependency.whl'
    with zipfile.ZipFile(wheel, 'w') as archive:
        archive.writestr(name, b'other build')
    with pytest.raises(ValueError):
        runner.installed_wheel_files(wheel)


def test_notebook_phase_discovery_does_not_execute_customer_imports(runner):
    source = b'import customer_model_not_installed_on_client\nPHASES = ("train", "reload")\nraise RuntimeError("must not execute on client")'
    assert runner.workload_phases(source) == ['train', 'reload']
    assert runner.workload_phases(b'PHASES: tuple[str, ...] = ("train",)') == [
        'train'
    ]


@pytest.mark.parametrize('declaration', [
    'PHASES = tuple(["train"])',
    'PHASES = ()',
    'PHASES = ("train", "train")',
    'PHASES = ("../escape",)',
    'PHASES = ("platform-prerequisite",)',
    'PHASES = ("summary",)',
    'PHASES = ("train",)\nPHASES = ("reload",)',
])
def test_notebook_requires_a_literal_phase_declaration(runner, declaration):
    with pytest.raises(ValueError, match='literal PHASES'):
        runner.workload_phases(declaration)


@pytest.mark.parametrize('name', [
    'wheel_mlops_lifecycle.py',
    'wheel_mlops_platform.py',
    'wheel_gpu_smoke.py',
    'lifecycle_kernel.py',
    'lifecycle_notebook.py',
    'client.py',
    'run.py',
])
def test_notebook_rejects_reserved_workload_basename_before_reading_sources(
        runner, tmp_path, monkeypatch, name):
    from types import SimpleNamespace
    path = tmp_path / name
    path.write_text('PHASES = ("train",)')

    def git_output(command, **kwargs):
        assert 'rev-parse' in command, 'Reserved workload must fail before source collection'
        return 'a' * 40

    monkeypatch.setattr(runner.subprocess, 'check_output', git_output)
    with pytest.raises(ValueError, match='basename is reserved'):
        runner.execute(SimpleNamespace(workload=path), tmp_path)
