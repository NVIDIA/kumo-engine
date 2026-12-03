#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check component locations, explicit wheel inputs and import boundaries."""
import ast
import json
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# Groups whose Python code each group may import, besides its own.
# development/ may import anything; nothing may import development/.
ALLOWED_GROUPS = {
    'contracts': set(),
    'data': {'contracts'},
    'runtime': {'contracts', 'data'},
    'models': set(),
    'integrations': {'contracts', 'runtime'},
    'experimental': {'contracts', 'data', 'runtime'},
    'clients': {'contracts', 'data', 'runtime', 'integrations', 'experimental', 'models'},
    'apps': {'contracts', 'data', 'runtime', 'integrations', 'experimental', 'models', 'clients'},
}

# Top-level import names and the project that owns each.
STUDIO = 'apps/studio'
OWNERS = {
    'kumoapi': 'packages/contracts/kumo-api',
    'kumopql': 'packages/contracts/kumo-pql',
    'diskgraph': 'packages/data/diskgraph',
    'kumo_core': 'packages/runtime/kumo-core',
    'kumo_adls': 'packages/integrations/kumo-adls',
    'kumo_bigquery': 'packages/integrations/kumo-bigquery',
    'kumo_databricks': 'packages/integrations/kumo-databricks',
    'kumo_gcs': 'packages/integrations/kumo-gcs',
    'kumo_s3': 'packages/integrations/kumo-s3',
    'kumo_snowflake': 'packages/integrations/kumo-snowflake',
    'kumo_engine_version': 'packages/clients/kumo-engine',
    'kumoai_studio': 'packages/clients/kumo-sdk',
    'kumo_glove_6b_50d': 'packages/models/glove-6b-50d',
    'tfm': 'packages/experimental/kumo-transaction',
    'scripts': 'development/tooling',
    'tests': 'development/testing',
    **{name: STUDIO for name in [
        'async_utils', 'common_utils', 'io_utils', 'monitoring', 'pool', 'rest',
        'service_framework', 'statedb', 'temporalio_commons', 'test', 'tmux_tools', 'tools']},
}
# Subpackages of the shared `kumo` namespace outside Studio. Every other
# `kumo.<name>` belongs to Studio.
KUMO_NAMESPACE = {
    '_managed_paths': 'packages/contracts/kumo-settings',
    'settings': 'packages/contracts/kumo-settings',
    'engine': 'packages/clients/kumo-engine',
    'pytorch': 'packages/experimental/kumo-pytorch',
}

# Existing imports that break the group rules, all in tests, examples or
# tooling. Remove an entry once its import is gone; new ones fail the check.
ALLOWED_EXCEPTIONS = {
    # Engine tests reuse Studio's filesystem helpers.
    ('packages/clients/kumo-engine/test/test_absolute_training_bounds.py', STUDIO),
    # Skipped DiskGraph tests that still name retired Studio and engine modules.
    ('packages/data/diskgraph/diskgraph-pybind/python/tests/test_ttng.py', STUDIO),
    ('packages/data/diskgraph/diskgraph-pybind/python/tests/test_ttng.py', 'packages/clients/kumo-engine'),
    # The kumo-pytorch e2e baseline compares against kumo-engine.
    ('packages/experimental/kumo-pytorch/e2e/baselines/kumo_engine_hm.py', 'packages/clients/kumo-engine'),
    # Studio release and local-stack tests exercise repository tooling.
    ('apps/studio/test/release_tests/test_build_kumo_images.py', 'development/tooling'),
    ('apps/studio/test/test_seed_playwright_local_stack.py', 'development/tooling'),
}

# Studio's top-level packages already import each other in one cycle.
# A new cycle, or a change to this one, fails the check.
KNOWN_CYCLES = [{
    'apps/studio/async_utils', 'apps/studio/common_utils', 'apps/studio/io_utils',
    'apps/studio/kumo', 'apps/studio/monitoring', 'apps/studio/pool', 'apps/studio/rest',
    'apps/studio/service_framework', 'apps/studio/statedb', 'apps/studio/temporalio_commons',
}]

NOT_RUNTIME = {'test', 'tests', 'testing', 'e2e', 'examples', 'notebooks', 'benchmarks', 'scripts'}


def group_of(project):
    parts = project.split('/')
    return parts[1] if parts[0] == 'packages' else parts[0]


def is_runtime(path):
    name = path.rsplit('/', 1)[-1]
    if name.startswith('test_') or name.endswith('_test.py') or name == 'conftest.py':
        return False
    return not NOT_RUNTIME & set(path.split('/')[:-1])


def imported_roots(source):
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            if node.module == 'kumo':
                yield from (f'kumo.{alias.name}' for alias in node.names)
            else:
                yield node.module


def owner_of(module, project):
    """The project that provides `module`; a project's own top-level names win."""
    parts = module.split('.')
    if parts[0] == 'kumo':
        return KUMO_NAMESPACE.get(parts[1], STUDIO) if len(parts) > 1 else None
    for base in [ROOT / project, ROOT / project / 'src']:
        if (base / parts[0]).is_dir() or (base / f'{parts[0]}.py').is_file():
            return project
    return OWNERS.get(parts[0])


def unit_of(path, owner, module=None):
    """Studio splits into its top-level packages for the cycle check."""
    if owner != STUDIO:
        return owner
    name = module.split('.')[0] if module else path.split('/')[2]
    return f'{STUDIO}/{name}'


def check_imports(tracked, projects, errors):
    seen, edges = set(), {}
    for path in tracked:
        if not path.endswith('.py'):
            continue
        project = max((p for p in projects if path.startswith(p + '/')), key=len, default=None)
        if project is None:
            continue
        try:
            modules = set(imported_roots((ROOT / path).read_bytes()))
        except SyntaxError as error:
            errors.append(f'{path}: cannot parse for the import check ({error.msg})')
            continue
        for module in modules:
            target = owner_of(module, project)
            if target is None:
                continue
            source_group, target_group = group_of(project), group_of(target)
            allowed = source_group == 'development' or (target_group != 'development' and (
                source_group == target_group or target_group in ALLOWED_GROUPS.get(source_group, set())))
            if (path, target) in ALLOWED_EXCEPTIONS:
                seen.add((path, target))
            elif not allowed:
                errors.append(f'{path}: {project} must not import {target} ({module})')
            source, imported = unit_of(path, project), unit_of(path, target, module)
            if is_runtime(path) and source != imported:
                edges.setdefault(source, set()).add(imported)
    for path, target in sorted(ALLOWED_EXCEPTIONS - seen):
        errors.append(f'Stale import exception, remove it: {path} -> {target}')
    cycles = [cycle for cycle in strongly_connected(edges) if len(cycle) > 1]
    for cycle in cycles:
        if cycle not in KNOWN_CYCLES:
            errors.append('Import cycle: ' + ', '.join(sorted(cycle)))
    for cycle in KNOWN_CYCLES:
        if cycle not in cycles:
            errors.append('Known import cycle changed, update KNOWN_CYCLES: ' + ', '.join(sorted(cycle)))


def strongly_connected(edges):
    """Tarjan's algorithm over the runtime import graph."""
    index, low, stack, on_stack, components = {}, {}, [], set(), []

    def visit(node):
        index[node] = low[node] = len(index)
        stack.append(node)
        on_stack.add(node)
        for target in edges.get(node, ()):
            if target not in index:
                visit(target)
                low[node] = min(low[node], low[target])
            elif target in on_stack:
                low[node] = min(low[node], index[target])
        if low[node] == index[node]:
            component = set()
            while True:
                member = stack.pop()
                on_stack.discard(member)
                component.add(member)
                if member == node:
                    break
            components.append(component)

    for node in list(edges):
        if node not in index:
            visit(node)
    return components


def check_namespace(projects, errors):
    for project in projects:
        for base in [ROOT / project / 'kumo', ROOT / project / 'src' / 'kumo']:
            if not base.is_dir():
                continue
            for child in base.iterdir():
                name = child.stem if child.suffix == '.py' else child.name
                if name.startswith('__') or not (child.is_dir() or child.suffix == '.py'):
                    continue
                owner = KUMO_NAMESPACE.get(name, STUDIO)
                if owner != project:
                    errors.append(f'kumo.{name} in {project} is owned by {owner} (KUMO_NAMESPACE)')


def main():
    errors = []
    workspace = tomllib.loads((ROOT / 'pyproject.toml').read_text())
    if 'project' in workspace:
        errors.append('The repository workspace must not also package Studio.')
    members = workspace['tool']['uv']['workspace']['members']
    names = {}
    for member in members:
        manifest = ROOT / member / 'pyproject.toml'
        if not manifest.is_file():
            errors.append(f'Missing workspace manifest: {member}')
            continue
        name = tomllib.loads(manifest.read_text())['project']['name']
        if name in names:
            errors.append(f'Duplicate distribution {name}: {names[name]}, {member}')
        names[name] = member
    if names.get('kumo') != STUDIO:
        errors.append('Studio must be packaged from apps/studio.')
    bundle = []
    for line in (ROOT / 'packages/engine-bundle.txt').read_text().splitlines():
        if not line or line.startswith('#'):
            continue
        if line in bundle:
            errors.append(f'Duplicate engine bundle input: {line}')
        bundle.append(line)
        if 'packages/' + line not in members:
            errors.append(f'Engine bundle input is not a workspace member: {line}')
    if 'clients/kumo-sdk' in bundle:
        errors.append('The remote SDK must not enter the engine bundle.')
    if 'data/diskgraph' in bundle:
        errors.append('DiskGraph must use the separate native build stage.')
    moves = json.loads((ROOT / 'development/repository-moves.json').read_text())['moves']
    tracked = [p for p in subprocess.check_output(['git', 'ls-files', '-z'], cwd=ROOT).decode().split('\0') if p]
    for old in moves:
        if old == 'Makefile':
            continue  # Intentionally retained as a compatibility command entry point.
        if any(path == old or path.startswith(old + '/') for path in tracked):
            errors.append(f'Obsolete tracked location: {old}')
    for manifest in [ROOT / path for path in tracked if path.endswith('package.json')]:
        data = json.loads(manifest.read_text())
        for group in ['dependencies', 'devDependencies', 'optionalDependencies']:
            for name, version in data.get(group, {}).items():
                if isinstance(version, str) and version.startswith('file:'):
                    target = manifest.parent / version[5:]
                    if not (target / 'package.json').is_file():
                        errors.append(f'{manifest.relative_to(ROOT)}: missing local package {name}: {version}')
    for path in tracked:
        p = ROOT / path
        if p.is_symlink() and not p.exists():
            errors.append(f'Dangling tracked symlink: {path}')
    for member in members:
        if member != STUDIO and group_of(member) not in ALLOWED_GROUPS:
            errors.append(f'Workspace member outside the apps/ and packages/ groups: {member}')
    # Owners plus the non-package development areas whose imports are checked.
    projects = set(members) | set(OWNERS.values()) | set(KUMO_NAMESPACE.values())
    projects.add('development/benchmarks')
    check_namespace(projects, errors)
    check_imports(tracked, projects, errors)
    for error in errors:
        print(error)
    if errors:
        return 1
    print(f'Layout valid: {len(members)} workspace projects; {len(bundle)} explicit Python bundle inputs.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
