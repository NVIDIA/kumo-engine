# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run the shared small lifecycle with the Databricks notebook package environment."""


def execute(config, dbutils):
    import hashlib
    import importlib.metadata
    import importlib.util
    import json
    import os
    import shutil
    import subprocess
    import sys
    import tempfile
    import traceback
    from pathlib import Path
    from uuid import uuid4

    runtime_token = ''
    root = Path(tempfile.mkdtemp(prefix='kumo-databricks-lifecycle-'))
    payload, evidence, lifecycle = root / 'payload', root / 'evidence', root / 'lifecycle'
    payload.mkdir()
    evidence.mkdir()
    package_environment = config['package_environment']
    native = package_environment == 'native'
    report = dict(
        package_environment=package_environment,
        status='failed', attempt=config['attempt'],
        source_commit=config['source_commit'],
        wheel_sha256=config['candidate']['wheel_sha256'], identity=None,
        denied_storage=config.get('denied_storage'),
        execution_id=uuid4().hex[:12],
        runtime=os.environ.get('DATABRICKS_RUNTIME_VERSION'),
        notebook_path=config['notebook_path'], payload=config['assets'],
        test_sources=config['test_sources'], phases={}, required_gaps={
            'native_ui':
            dict(status='blocked',
                 reason='PAT does not authenticate the native browser'),
            'nonzero_drift_sensitivity':
            dict(status='not implemented',
                 reason='Nonzero drift sensitivity is not tested'),
            'interrupted_remote_writer':
            dict(status='not implemented',
                 reason='Active remote writer interruption is not exercised'),
            'exported_epoch_history':
            dict(status='not implemented',
                 reason='Full epoch history is not available in model exports'),
        })
    custom = config.get('workload')
    if custom is not None:
        report['workload'] = custom
        report['required_gaps'] = {
            'native_ui': report['required_gaps']['native_ui']
        }
    try:
        from databricks.sdk import WorkspaceClient

        assert os.environ.get('KUMO_DATABRICKS_TEST_PAT') is None
        context = dbutils.notebook.entry_point.getDbutils().notebook(
        ).getContext()
        assert context.notebookPath().get() == config['notebook_path']
        assert os.environ.get('DATABRICKS_RUNTIME_VERSION')
        workspace = WorkspaceClient()
        user = workspace.current_user.me().user_name
        assert user == config[
            'expected_user'], 'Notebook identity differs from the configured test principal'
        authorization = workspace.config.authenticate()['Authorization']
        assert authorization.startswith('Bearer ')
        runtime_token = authorization.removeprefix('Bearer ')
        report['identity'] = user
        env = dict(os.environ, DATABRICKS_HOST=workspace.config.host,
                   DATABRICKS_TOKEN=runtime_token, DATABRICKS_AUTH_TYPE='pat',
                   KUMO_MLOPS_EXPECTED_DATABRICKS_USER=user, MPLBACKEND='Agg',
                   MLFLOW_HTTP_REQUEST_TIMEOUT='300',
                   MLFLOW_HTTP_REQUEST_MAX_RETRIES='2')
        for name, asset in config['assets'].items():
            target = payload / name
            shutil.copyfile(asset['path'], target)
            assert target.stat().st_size == asset['size']
            assert hashlib.sha256(
                target.read_bytes()).hexdigest() == asset['sha256']
        helper_spec = importlib.util.spec_from_file_location(
            'lifecycle_helpers', payload / 'wheel_mlops_lifecycle.py')
        helpers = importlib.util.module_from_spec(helper_spec)
        helper_spec.loader.exec_module(helpers)
        wheel = payload / config['candidate']['wheel_file']
        python = sys.executable
        flag = '-Ps' if native else '-I'
        pip_env = dict(os.environ)
        pip_env.pop('DATABRICKS_TOKEN', None)
        baseline = None
        if native:
            baseline_directory = (Path(tempfile.gettempdir()) /
                                  ('kumo-databricks-pip-' + config['attempt']))
            baseline = evidence / 'pip-check-before.log'
            shutil.copyfile(baseline_directory / baseline.name, baseline)
            stderr = baseline_directory / 'pip-check-before.stderr.log'
            if stderr.exists():
                shutil.copyfile(stderr, evidence / stderr.name)
            shutil.rmtree(baseline_directory)
            # Forward the managed notebook's package directory to fresh workers.
            notebook_site = Path(importlib.metadata.distribution(
                'kumo-engine').locate_file('')).resolve()
            env['PYTHONPATH'] = str(notebook_site)
            pip_env['PYTHONPATH'] = str(notebook_site)
        else:
            venv = root / 'venv'
            subprocess.run([sys.executable, '-I', '-m', 'venv', '--without-pip',
                            str(venv)], env=pip_env, check=True, timeout=120)
            python = str(venv / 'bin/python')
            with (evidence / 'install.log').open('w') as log:
                install = [
                    sys.executable, '-I', '-m', 'pip', '--isolated', '--python',
                    python, 'install', '--index-url', 'https://pypi.org/simple',
                    'pip', str(wheel) +
                    '[databricks,mlflow,s3,pytorch]'
                ]
                if custom is not None:
                    install += [str(payload / name) for name in custom['wheels']]
                if config.get('accelerator') == 'gpu':
                    tools_spec = importlib.util.spec_from_file_location(
                        'workload_tools', payload / 'wheel_mlops_workload.py')
                    tools = importlib.util.module_from_spec(tools_spec)
                    tools_spec.loader.exec_module(tools)
                    install += tools.pytorch_install_args('gpu')
                if helpers.execute(install, root, log, 900, env=pip_env):
                    raise RuntimeError('Isolated wheel installation failed')
            subprocess.run([python, flag, '-c', 'import kumo.pytorch'],
                           env=pip_env, check=True, timeout=120)
        log = evidence / ('native-pip-check.log' if native else 'isolated-pip-check.log')
        pip_returncode = helpers.capture_pip_check(python, flag, log, env=pip_env)
        conflicts = helpers.pip_conflicts(log, baseline=baseline, platform='databricks')
        report['pip_check_returncode'] = int(bool(conflicts) or (not native and pip_returncode))
        if native:
            report['environment'] = helpers.check_install(
                wheel, config['candidate']['expected_version'], managed=True)
            import transformers

            import kumo.pytorch

            report['native_imports'] = dict(pytorch=kumo.pytorch.__name__,
                                            transformers=transformers.__version__)
        if report['pip_check_returncode']:
            raise RuntimeError('Package conflicts: ' + '; '.join(conflicts))
        profile = dict(platform='databricks', catalog='kumo_test_catalogue',
                       schema='kumo_test', cluster_id=config['cluster_id'],
                       artifact_root=config['artifact_root'],
                       experiment=config['experiment'],
                       model_prefix='KUMO_TEST_MLOPS', identity='ambient',
                       accelerator=config.get('accelerator', 'cpu'), execution_context='databricks',
                       environment='managed' if native else 'venv')
        if config.get('denied_artifact_root'):
            profile['denied_artifact_root'] = config['denied_artifact_root']
        profile_path = root / 'profile.json'
        profile_path.write_text(json.dumps(profile))
        command = [
            python, flag,
            str(payload / 'wheel_mlops_lifecycle.py'), '--execute-platform',
            '--platform-config',
            str(profile_path), '--attempt', config['attempt'], '--wheel',
            str(wheel), '--expected-version',
            config['candidate']['expected_version'], '--output-dir',
            str(lifecycle), '--phase-timeout', '600'
        ]
        if baseline is not None:
            command += ['--pip-check-baseline', str(baseline)]
        if custom is not None:
            command += ['--workload', str(payload / custom['file'])]
        with (evidence / 'lifecycle.log').open('w') as log:
            helpers.execute(command, root, log, 3000, env=env)
        summary = json.loads((lifecycle / 'summary.json').read_text())
        report['lifecycle_status'] = summary['status']
        report['phases'] = summary['phases']
        expected_phases = ({'platform-prerequisite', *custom['phases']} if
                           custom else {'fit', 'score', 'evaluate', 'negative'})
        report['engine_checks'] = (
            'passed' if report['lifecycle_status'] in ('passed', 'blocked')
            and set(report['phases']) == expected_phases
            and all(p['status'] == 'passed'
                    for p in report['phases'].values()) else 'incomplete')
        report['status'] = (
            'failed' if report['lifecycle_status'] == 'failed' else
            'blocked' if report['engine_checks'] == 'passed' or any(
                p['status'] == 'blocked'
                for p in report['phases'].values()) else 'failed')
    except Exception:
        report['error'] = traceback.format_exc()
        if runtime_token:
            report['error'] = report['error'].replace(runtime_token,
                                                      '[REDACTED]')
    finally:
        for pattern in ('*.json', '*.log'):
            for path in lifecycle.glob(pattern):
                shutil.copyfile(path, evidence / path.name)
        (evidence / 'lifecycle-result.json').write_text(
            json.dumps(report, indent=2))
        destination = Path(config['output'])
        destination.mkdir(parents=True, exist_ok=False)
        inventory = {}
        for path in evidence.iterdir():
            if path.is_file():
                text = path.read_text(errors='replace')
                if runtime_token:
                    text = text.replace(runtime_token, '[REDACTED]')
                target = destination / path.name
                target.write_text(text)
                inventory[path.name] = hashlib.sha256(
                    target.read_bytes()).hexdigest()
        receipt = dict(attempt=config['attempt'], status=report['status'],
                       execution_id=report['execution_id'],
                       source_commit=config['source_commit'],
                       output=config['output'], files=inventory)
        print('KUMO_DATABRICKS_LIFECYCLE_RECEIPT=' + json.dumps(receipt),
              flush=True)
