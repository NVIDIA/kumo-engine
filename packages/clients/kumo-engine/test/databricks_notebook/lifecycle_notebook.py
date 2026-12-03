# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run the same small lifecycle as Snowflake in an actual Databricks notebook."""
import argparse
import json
import re
import shlex
import subprocess
import sys
import uuid
from pathlib import Path

from client import Client, admit_cluster, configuration
from run import (
    HERE,
    asset,
    candidate_path,
    digest,
    notebook_export,
    read_candidate,
    save,
    submit_and_wait,
    successful_task,
)

sys.path.append(str(HERE.parent))
from wheel_mlops_workload import (  # noqa: E402,F401
    check_workload_wheels,
    installed_wheel_files,
    workload_phases,
)


def notebook(spec, kernel_source=None):
    if kernel_source is None:
        kernel_source = (HERE / 'lifecycle_kernel.py').read_text()
    code = 'CONFIG = ' + repr(
        spec) + '\n' + kernel_source + '\nexecute(CONFIG, dbutils)'
    candidate = spec['candidate']
    wheel = spec['assets'][candidate['wheel_file']]['path']
    requirements = [
        'kumo-engine[databricks,mlflow,s3,pytorch] @ ' +
        Path(wheel).as_uri() + '#sha256=' + candidate['wheel_sha256']
    ]
    for name in spec.get('workload', {}).get('wheels', ()):
        asset = spec['assets'][name]
        requirements.append(Path(asset['path']).as_uri() + '#sha256=' + asset['sha256'])
    codes = [
        'import hashlib, platform\n'
        'from pathlib import Path\n'
        "assert platform.machine() == 'x86_64', platform.machine()\n"
        f"with Path({wheel!r}).open('rb') as candidate:\n"
        f"    assert hashlib.file_digest(candidate, 'sha256').hexdigest() == "
        f"{candidate['wheel_sha256']!r}",
        '%pip install ' + shlex.join(requirements),
        'dbutils.library.restartPython()',
        code,
    ]
    if spec['package_environment'] == 'native':
        asset = spec['assets']['wheel_mlops_lifecycle.py']
        before_name = 'kumo-databricks-pip-' + spec['attempt']
        codes[0] += (
            '\nimport os, sys, tempfile\n'
            f'helper_path = Path({asset["path"]!r})\n'
            'helper_source = helper_path.read_bytes()\n'
            f"assert hashlib.sha256(helper_source).hexdigest() == {asset['sha256']!r}\n"
            "helper_scope = dict(__name__='lifecycle_pip', __file__=str(helper_path))\n"
            "exec(compile(helper_source, str(helper_path), 'exec'), helper_scope)\n"
            f'before = Path(tempfile.gettempdir()) / {before_name!r}\n'
            'before.mkdir(mode=0o700)\n'
            "pip_env = dict(os.environ, PYTHONPATH=os.pathsep.join(\n"
            "    path for path in sys.path if Path(path).is_absolute()\n"
            "    and Path(path).name in ('site-packages', 'dist-packages')))\n"
            "pip_env.pop('DATABRICKS_TOKEN', None)\n"
            "helper_scope['capture_pip_check'](sys.executable, '-Ps',\n"
            "    before / 'pip-check-before.log', env=pip_env)\n"
            "print((before / 'pip-check-before.log').read_text())"
        )
    else:
        # The kernel stages and installs the verified wheel in an attempt venv.
        codes = [codes[0], code]
    return dict(
        nbformat=4, nbformat_minor=5, metadata=dict(kernelspec=dict(
            name='python3', language='python', display_name='Python 3')),
        cells=[
            dict(cell_type='code', id=spec['attempt'] + '-' + str(i),
                 metadata={}, execution_count=None, outputs=[],
                 source=c.splitlines(True)) for i, c in enumerate(codes)
        ])


def collect(client, run, spec, submitted, root):
    model = notebook_export(client, successful_task(run), root)
    if ([''.join(c['command']) for c in model['commands']
         ] != [''.join(c['source']) for c in submitted['cells']]
            or any(c['state'] != 'finished' for c in model['commands'])):
        raise ValueError(
            'Lifecycle exported cells differ from submitted execution')
    receipts = []
    for command in model['commands']:
        for result in (command.get('results') or {}).get('data', []):
            if result.get('type') == 'ansi':
                for line in result['data'].splitlines():
                    if line.startswith('KUMO_DATABRICKS_LIFECYCLE_RECEIPT='):
                        receipts.append(json.loads(line.split('=', 1)[1]))
    if len(receipts) != 1:
        raise ValueError('Expected one actual lifecycle receipt')
    receipt = receipts[0]
    if (receipt.get('attempt') != spec['attempt']
            or receipt.get('source_commit') != spec['source_commit']
            or receipt.get('output') != spec['output'] or
            not re.fullmatch(r'[0-9a-f]{12}', receipt.get('execution_id', ''))
            or 'lifecycle-result.json' not in receipt.get('files', {})):
        raise ValueError('Lifecycle receipt does not identify this execution')
    output = root / 'outputs'
    output.mkdir()
    for name, expected in receipt['files'].items():
        if not re.fullmatch(r'[A-Za-z0-9_.-]+', name) or not re.fullmatch(
                r'[0-9a-f]{64}', expected):
            raise ValueError('Invalid lifecycle evidence inventory')
        content = client.api('/api/2.0/fs/files' + spec['output'] + '/' + name,
                             binary=True)
        if digest(content) != expected:
            raise ValueError('Lifecycle output checksum mismatch: ' + name)
        (output / name).write_bytes(content)
    report = json.loads((output / 'lifecycle-result.json').read_text())
    if (spec.get('package_environment') not in ('native', 'isolated')
            or report.get('package_environment') != spec['package_environment']
            or report.get('attempt') != spec['attempt']
            or report.get('source_commit') != spec['source_commit']
            or report.get('wheel_sha256') != spec['candidate']['wheel_sha256']
            or report.get('payload') != spec['assets']
            or report.get('test_sources') != spec['test_sources']
            or report.get('denied_storage') != spec.get('denied_storage')
            or report.get('workload') != spec.get('workload')
            or report.get('notebook_path') != spec['notebook_path']
            or report.get('identity') != spec['expected_user']
            or report.get('execution_id') != receipt['execution_id']):
        raise ValueError(
            'Lifecycle stored report identity differs from execution')
    save(root / 'receipt.json', receipt)
    return report


def engine_verdict(report):
    if report.get('package_environment') not in ('native', 'isolated'):
        raise ValueError('Lifecycle report lacks its package environment')
    if report.get('lifecycle_status') not in ('passed', 'blocked'):
        raise ValueError('Lifecycle harness failed or lacks its overall status')
    custom = report.get('workload')
    positive_names = custom['phases'] if custom else ('fit', 'score',
                                                      'evaluate')
    expected = ({'platform-prerequisite', *positive_names}
                if custom else {'fit', 'score', 'evaluate', 'negative'})
    phases = report.get('phases', {})
    states = {
        name: phases.get(name, {}).get('status', 'blocked')
        for name in expected
    }
    for name, phase in phases.items():
        if phase.get('status') == 'passed':
            if phase.get('returncode') != 0:
                raise ValueError(
                    'Passed lifecycle receipt has a nonzero or missing worker exit code: '
                    + name)
            if custom and phase.get('workload',
                                    {}).get('sha256') != custom['sha256']:
                raise ValueError(
                    'Customer phase lacks the selected workload hash: ' + name)
            if (phase.get('environment', {}).get('sha256')
                    != report['wheel_sha256'] or phase.get('platform', {}).get(
                        'placement', {}).get('context') != 'databricks'
                    or phase.get('platform', {}).get(
                        'placement', {}).get('user') != report['identity']):
                raise ValueError(
                    'Passed lifecycle phase lacks installed-wheel runtime/identity evidence: '
                    + name)
    positive = all(states[n] == 'passed' for n in positive_names)
    complete = set(phases) == expected and all(s == 'passed'
                                               for s in states.values())
    if positive or complete:
        if report.get('pip_check_returncode') != 0:
            raise ValueError('Lifecycle dependency admission did not pass')
        if (report['package_environment'] == 'native'
                and (report.get('environment', {}).get('sha256')
                     != report['wheel_sha256'] or report.get(
                         'native_imports', {}).get('pytorch') != 'kumo.pytorch'
                     or not report.get('native_imports', {}).get('transformers'))):
            raise ValueError(
                'Native Databricks notebook imports were not verified')
    return dict(positive_lifecycle='passed' if positive else 'incomplete',
                engine_checks='passed' if complete else 'incomplete',
                phases=states, full_qualification='incomplete',
                remaining_requirements=report.get('required_gaps', {}))


def denied_storage(client, config):
    volume = config['denied_volume']
    name = '.'.join(volume.split('/')[2:])
    try:
        metadata = client.api('/api/2.1/unity-catalog/volumes/' + name)
        if metadata.get('full_name') != name:
            raise ValueError('Denied-storage metadata names another Volume')
        client.api('/api/2.0/fs/directories' + volume)
    except RuntimeError as error:
        if str(error) == 'Databricks API HTTP 404':
            return dict(status='blocked', volume=volume,
                        reason='Create TEST_DENIED and grant read access')
        if str(error) == 'Databricks API HTTP 403':
            return dict(
                status='blocked', volume=volume,
                reason='The test identity cannot read the TEST_DENIED Volume')
        raise
    return dict(status='ready', volume=volume,
                artifact_root=volume + '/mlops-validation/lifecycle')


def execute(args, root):
    repo = HERE.parents[3]
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo,
                                     text=True).strip()
    paths = [
        HERE / n for n in ('lifecycle_kernel.py', 'lifecycle_notebook.py',
                           'client.py', 'run.py')
    ]
    paths += [
        HERE.parent / n
        for n in ('wheel_mlops_lifecycle.py', 'wheel_mlops_platform.py',
                  'wheel_gpu_smoke.py', 'wheel_mlops_workload.py')
    ]
    custom_path = getattr(args, 'workload', None)
    extra_wheels = getattr(args, 'workload_wheel', None) or []
    if extra_wheels and custom_path is None:
        raise ValueError('--workload-wheel requires --workload')
    if custom_path is not None:
        custom_path = custom_path.resolve(strict=True)
        if custom_path.name in {path.name for path in paths}:
            raise ValueError(
                'Workload basename is reserved for a notebook helper')
        paths.append(custom_path)
    committed, sources = {}, {}
    for path in paths:
        relative = path.relative_to(repo).as_posix()
        content = subprocess.check_output(
            ['git', 'show', commit + ':' + relative], cwd=repo)
        if path.read_bytes() != content:
            raise ValueError(
                'Commit the exact lifecycle test inputs before execution: ' +
                relative)
        committed[path.name] = content
        sources[relative] = digest(content)
    candidate = read_candidate(args.candidate)
    custom = None
    if custom_path is not None:
        names = [custom_path.name] + [wheel.name for wheel in extra_wheels]
        reserved = (set(committed) -
                    {custom_path.name}) | {candidate['wheel_file']}
        if len(set(names)) != len(names) or set(names) & reserved:
            raise ValueError('Workload asset names must be unique')
        custom = dict(file=custom_path.name,
                      sha256=digest(committed[custom_path.name]),
                      phases=workload_phases(committed[custom_path.name]),
                      wheels=[wheel.name for wheel in extra_wheels])
        check_workload_wheels(args.wheel, extra_wheels)
    accelerator = getattr(args, 'accelerator', 'cpu')
    if accelerator == 'gpu' and custom is None:
        raise ValueError('GPU notebook validation requires a customer workload')
    config = configuration(args.cluster_id)
    if accelerator == 'gpu':
        config['accelerator'] = accelerator
    if not config['expected_user'].strip():
        raise ValueError(
            'KUMO_DATABRICKS_TEST_USER must identify the dedicated test principal'
        )
    client = Client(config)
    if accelerator == 'cpu':
        admit_cluster(client, config['cluster_id'])
    else:
        admit_cluster(client, config['cluster_id'], accelerator)
    storage = denied_storage(client, config)
    assets = {}
    for name in ('wheel_mlops_lifecycle.py', 'wheel_mlops_platform.py',
                 'wheel_gpu_smoke.py', 'wheel_mlops_workload.py'):
        local = HERE.parent / name
        assets[name], _ = asset(client, config['volume'], name,
                                digest(committed[name]), local)
    if custom is not None:
        for local in (custom_path, *extra_wheels):
            checksum = custom['sha256'] if local == custom_path else digest(
                local.read_bytes())
            assets[local.name], _ = asset(client, config['volume'], local.name,
                                          checksum, local)
    attempt = uuid.uuid4().hex[:12]
    folder = '/Shared/kumo_test_catalogue/KUMO_TEST/lifecycle'
    spec = dict(
        attempt=attempt, candidate=candidate, assets=assets,
        package_environment=args.package_environment,
        expected_user=config['expected_user'],
        denied_storage=storage, source_commit=commit, test_sources=sources,
        cluster_id=config['cluster_id'],
        notebook_path=folder + '/kumo-test-lifecycle-' + attempt,
        experiment=folder + '/KUMO_TEST_MLOPS',
        artifact_root=config['volume'].removesuffix('/notebook-ui') +
        '/lifecycle',
        output=config['volume'] + '/lifecycle/runs/' + attempt + '/outputs')
    if accelerator == 'gpu':
        spec['accelerator'] = accelerator
    if custom is not None:
        spec['workload'] = custom
        spec['model_version_limit'] = 20
    if storage['status'] == 'ready':
        spec['denied_artifact_root'] = storage['artifact_root']
    save(root / 'scenario.json', spec)
    client.api('/api/2.0/workspace/mkdirs', 'POST', dict(path=folder))
    from cleanup import AttemptResources
    with AttemptResources(client, config, spec, root,
                          lifecycle=True) as resources:
        assets[candidate['wheel_file']], _ = asset(
            client,
            config['volume'] + '/lifecycle/runs/' + attempt + '/payload',
            candidate['wheel_file'], candidate['wheel_sha256'], args.wheel)
        save(root / 'scenario.json', spec)
        submitted = notebook(spec, committed['lifecycle_kernel.py'].decode())
        save(root / 'notebook.ipynb', submitted)
        resources.prepare_experiment()
        run = submit_and_wait(client, config, spec, submitted, root,
                              args.timeout, task_timeout=5400,
                              resources=resources)
        report = collect(client, run, spec, submitted, root)
        report.update(github_or_local_notebook_run=run['run_id'],
                      verdict=engine_verdict(report))
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--candidate', type=Path, default=candidate_path(),
                        help='Runtime manifest for the selected checkout wheel')
    parser.add_argument('--engine-checks-only', action='store_true',
                        help='Require engine phases; retain UI gaps')
    parser.add_argument('--accelerator', choices=('cpu', 'gpu'), default='cpu')
    parser.add_argument('--cluster-id', required=True,
                        type=lambda value: configuration(value)['cluster_id'])
    parser.add_argument('--package-environment', choices=('native', 'isolated'),
                        default='native')
    parser.add_argument('--wheel', type=Path)
    parser.add_argument(
        '--workload', type=Path,
        help='Committed workload module to execute in the notebook')
    parser.add_argument(
        '--workload-wheel', type=Path, action='append',
        help='Additional dependency wheel; repeat for each wheel')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--timeout', type=int, default=6000)
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error('Timeout must be positive')
    root = args.output_dir.resolve()
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    report = dict(
        status='planned',
        scope='Shared lifecycle inside a Databricks notebook')
    try:
        if args.execute:
            report = execute(args, root)
    except Exception as error:
        report = dict(status='failed', error=str(error))
    report['package_environment'] = args.package_environment
    save(root / 'summary.json', report)
    print('Result:', report['status'], 'Summary:', root / 'summary.json')
    if args.engine_checks_only and report.get(
            'verdict', {}).get('engine_checks') == 'passed':
        return 0
    return 0 if report['status'] in ('passed', 'planned') else 1


if __name__ == '__main__':
    sys.exit(main())
