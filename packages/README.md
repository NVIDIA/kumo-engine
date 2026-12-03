# Reusable packages

Directory groups describe ownership and allowed dependencies, not installation
names. Each project keeps its own manifest, tests and documentation.

| Group | Responsibility | May import |
| --- | --- | --- |
| `contracts/` | API schemas, PQL and settings | — |
| `data/` | DiskGraph storage, ingest, sampling and training-table execution | contracts |
| `runtime/` | Shared training/prediction runtime and existing GNN code | contracts, data |
| `integrations/` | Source providers and platform-specific integrations | contracts, runtime |
| `clients/` | Local engine SDK and remote Studio SDK | all groups above, experimental, models |
| `models/` | Model artifacts | — |
| `experimental/` | Packages whose APIs can still change: the PyTorch data API and the Kumo Transaction kit | contracts, data, runtime |
| `ui/` | Reusable web components | — |

`dev layout-check` enforces the import rules and the owners of the shared `kumo`
namespace.

The published engine wheel includes only the Python projects in
[engine-bundle.txt](engine-bundle.txt), plus the separately built native DiskGraph
wheel. A workspace project, experimental or not, is not automatically a release input.

See the [repository design](../docs/designs/repository-layout.md) for placement
rules and where foundation-model work starts.
