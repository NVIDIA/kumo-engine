# Repository layout

The root used to mix the Studio application, reusable engine packages, release
scripts, deployment configuration, examples and test trees. New work had several
plausible homes. The wheel builder also bundled any new project placed under
`packages/` without being asked.

## Target and ownership

```text
apps/
  studio/             Studio: Python packages, backend tests, frontend and deployment assets
packages/
  contracts/          API schemas, PQL and settings
  data/               DiskGraph
  runtime/            Shared engine runtime; the existing GNN implementation stays here
  integrations/       Source providers and platform integrations
  clients/            Local engine SDK (with its examples and agent skills) and remote Studio SDK
  models/             Model artifacts
  experimental/       Packages whose APIs can still change: kumo-pytorch, kumo-transaction
  ui/                 Reusable web component library
development/
  tooling/            Repository build, release and maintenance commands, and their tests
  testing/            Cross-component test harness and its environments
  benchmarks/         Cross-component workload generation and measurements
  config/             Shared development tool configuration
  third-party/        Dependency attribution inputs and build artifacts
docs/                 Shared architecture, development guidance and designs
```

A component owns its internal layout. Tests, examples, benchmarks and
experiments live with the component they exercise. Studio's backend tests live in
`apps/studio/test`. The tests for repository tooling live in
`development/tooling/scripts/tests`. `development/testing` holds only the
cross-component public test harness.

Studio's own operational utilities stay in `apps/studio/tools`. Repository
tooling lives in `development/tooling`:
- CI helpers (`ci`);
- the Faiss wheel build (`faiss-gpu-amd64`);
- the cloud cleanup and cost tools (`ec2`, `aws_cost`, `ecr_cleanup.py`);
- the DiskGraph and PQL import records (`migrations`).

Studio's component docs live in `apps/studio/docs`. Benchmarks that drive the
engine directly, such as the Kaggle probes, live in `development/benchmarks`.

`development/repository-moves.json` records the exact old-to-new path mapping
and the starting revision. It is a migration record, not a runtime path resolver.
No compatibility symlink tree recreates the old layout.

## Dependency rules

Python code may import its own group and the groups listed here:

| Group | May import |
| --- | --- |
| `contracts` | — |
| `data` | contracts |
| `runtime` | contracts, data |
| `models` | — |
| `integrations` | contracts, runtime |
| `experimental` | contracts, data, runtime |
| `clients` | contracts, data, runtime, integrations, experimental, models |
| `apps` | every `packages/` group |
| `development` | anything |

Nothing may import `development/`. `dev layout-check` enforces these rules on the
tracked Python files of every project, including tests and examples. It scans static
`import` statements; dynamic imports are not checked.
A few test-only imports already break the rules: engine tests use Studio
helpers, DiskGraph has two skipped tests that name retired modules, the
kumo-pytorch baseline imports kumo-engine, and Studio release tests import
repository tooling. These are listed one by one in the checker. A new violation
fails, and so does an entry whose import has gone.

The checker also rejects new runtime import cycles. Ten of Studio's top-level
packages already import each other in a cycle. The checker records that cycle,
and any change to it, or any new cycle, fails.

The shared `kumo` import namespace has one owner per subpackage:

| Subpackage | Owner |
| --- | --- |
| `kumo.settings`, `kumo._managed_paths` | `packages/contracts/kumo-settings` |
| `kumo.engine` | `packages/clients/kumo-engine` |
| `kumo.pytorch` | `packages/experimental/kumo-pytorch` |
| every other `kumo.*` | Studio |

A package that adds a `kumo.<name>` subpackage must register it, or the check fails.

## Preserved contracts and deliberate changes

These stay the same:
- Python distribution names, import namespaces and entry-point names;
- public SDK APIs and native crate boundaries.

This change does not extract GNN modules, add a family registry, move SDM from
another repository, or change model/index formats.

Studio becomes the `apps/studio` workspace project, and the root `pyproject.toml`
becomes a virtual workspace. Select Studio explicitly with
`uv sync --package kumo --extra dev --extra cpu`, or install it with pip from
`apps/studio`. Its runtime packages keep their original names, including the
shared `kumo` namespace. The Studio wheel ships only its runtime modules:
- the repository-only `scripts` and `tests` packages stay out;
- so do Studio's backend tests and the tooling tests.

Every Python project with a manifest is a workspace member except
`packages/experimental/kumo-transaction`. It stays a standalone uv project for
three reasons:
- It is a kit synced from upstream, with its own lock and its own uv pin.
- It requires Python 3.12 or later.
- Making it a member would add the third-party packages of its notebook, docs
  and model extras (more than a hundred) to the root lock.

`dev layout-check` still applies the import rules to it, and it never enters the
engine bundle.

## Engine wheel

The merged engine wheel reads `packages/engine-bundle.txt`. A workspace project
enters the wheel only if it is listed there. Adding a client, an experiment or a
grouping directory can't silently put it in the released wheel.

"Experimental" is a maturity label, not a release boundary. An experimental
package ships in the wheel only when it is listed. Today that means
`experimental/kumo-pytorch`, which every kumo-engine install includes.
DiskGraph keeps its separate native build step. The remote Studio SDK never
enters the bundle.

## Foundation-model work

Foundation-model work builds on `kumo.pytorch` and DiskGraph, not on the GNN
runtime. It starts in `packages/experimental/` as its own project, with its own
`kumo.<name>` namespace entry if it uses one. The Kumo Transaction kit is the
current example.

A project graduates to the group that matches its dependencies once its API is
stable. It then ships through the engine bundle when the engine depends on it.
Model artifacts go in `packages/models`. An independently operated worker
belongs under `apps/`; an adapter does not need a new app.

## Root contents

The root keeps:
- introductory and governance documents;
- Git, GitHub and agent discovery files, and CodeRabbit's configuration;
- the workspace manifest and lock, and release/legal files;
- small command entry points (`dev`, `Makefile`).

Some entries stay at the root because a tool or service finds them only there:
- `skills/` is the published copy of the agent skills, which the NVIDIA skills
  catalog and its CI read from that path.
- `.dockerignore` applies to every image built with the repository root as its
  context, whichever builder runs.
- `.mise.toml` and `mise.lock` pin the developer toolchain, including uv, where
  mise discovers them. `.temporal-cli-version` is the Temporal CLI pin beside them.
- `.stignore` is read by the Okteto/Syncthing sync of the repository root.
- `.gitleaks.toml` and `.trufflehog.yaml` configure secret scanning where gitleaks
  and CodeRabbit's TruffleHog look for them by default.

Shared tool configuration lives in `development/config`, and `dev`, Make and CI
pass explicit paths to it. Each project owns its own test configuration:
- Studio's pytest and coverage settings are in `apps/studio/pyproject.toml`;
- the root `pyproject.toml` configures only the repository tooling tests;
- each package keeps its own lint, format and type-check settings, and its
  pre-commit hooks use them.

## Contributor workflow

Use `./dev` with the prepared development Python interpreter for shared checks:

```bash
.venv/bin/python dev layout-check
.venv/bin/python dev test development/tooling/scripts/tests
.venv/bin/python dev lint apps/studio/rest
.venv/bin/python dev types
.venv/bin/python dev pre-commit run --all-files
```

Existing `make` commands remain available through a small root include. Each
package keeps its own test and build commands.

## Migration and validation

Moves and their consumers change together: workspace and build metadata, Docker
COPY destinations, npm local dependencies, workflows and path filters,
source-location helpers, fixture repositories, developer commands, agent guidance
and documentation links. Generated lockfiles are updated with their owning tools.
Imported provenance records and data fixtures are preserved byte-for-byte.

The migration has three commits:
1. Pure renames generated from the manifest.
2. Path rewrites, packaging and the engine bundle list.
3. The layout and import check, and these documents.

The full GPU matrix, cloud connector execution, image deployment and
full-scale workloads need their own environments. The PR's CI and validation
record covers what local checks cannot.

GitHub's PR-files API returns at most 3,000 files. This migration exceeds that,
so the PR change-map check can't list the complete file inventory. Review the
move manifest and the full Git diff locally.
