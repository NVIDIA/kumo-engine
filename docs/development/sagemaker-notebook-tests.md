# SageMaker notebook platform tests

The runner submits a SageMaker `NotebookJobStep` in a Pipeline with automatic
SageMaker Experiments creation disabled; lifecycle evidence uses MLflow. SageMaker runs
the notebook as a managed training job; the runner collects its executed
notebook, evidence files, and browser results. Local and GitHub execution use
the same entrypoint and resource configuration.

## Notebook execution

For SageMaker Distribution 3.6.1, `isolated` is the default and qualifying mode.
It uses a dedicated virtual environment and kernel as described in [PR #530](https://github.com/NVIDIA/kumo-engine/pull/530).
Use `native` as an opt-in diagnostic for in-place installation into the image's
interpreter. Select **both** in the workflow to run the modes independently
against one wheel.

Locally, select the mode with `--package-environment` on `run.py`. The isolated kernel uses the
checked-in hash-locked kernel tools.

The initialization script installs the selected complete wheel with `[sagemaker]`
into the selected interpreter and checks its dependencies. Isolated admission
requires a clean `pip check`. Native admission retains before-and-after logs and
rejects new or changed conflicts. The script registers that interpreter as the job's notebook kernel. The notebook verifies that it is
running the interpreter used to install the candidate.
The runner caches inputs in S3 by SHA256 and checks S3 checksums before reuse.
The default CPU case uses the unchanged AWS SageMaker Distribution 3.6.1 CPU image,
mirrored into the dedicated `kumo-mlops-validation` ECR repository and pinned
by its original digest. The execution role only needs access to that repository.

The public source is
`public.ecr.aws/sagemaker/sagemaker-distribution@sha256:c67c9ea12dcf5faa14496248553f6b441567137a75d533d0733a7671f00cf986`.
AWS publishes its [3.6.1 build inputs](https://github.com/aws/sagemaker-distribution/tree/main/build_artifacts/v3/v3.6/v3.6.1).
The private mirror is an account setup dependency. AWS's
[Distribution deployment recipe](https://aws.amazon.com/blogs/machine-learning/get-started-with-the-open-source-amazon-sagemaker-distribution/)
copies the public image into the account's ECR repository for managed notebook
execution. The public manifest above was fetched anonymously with HTTP 200 and
its SHA256 was verified on 2026-11-16. The complete image content and AWS build
inputs are public; the runtime mirror requires the configured execution role.
Keep the digest-preserving copy for the tested NotebookJobStep route rather than
substituting a public-registry URI without managed-job compatibility evidence.
An authorized administrator with Skopeo can populate the existing test repository
without changing its manifest or layers:

```sh
test_registry="$(PYTHONPATH=packages/clients/kumo-engine/test/sagemaker_notebook \
  python -c 'from config import ACCOUNT, REGION; print(f"{ACCOUNT}.dkr.ecr.{REGION}.amazonaws.com")')"
aws ecr get-login-password --region us-west-2 | skopeo login \
  --username AWS --password-stdin "$test_registry"
skopeo copy --all --preserve-digests \
  docker://public.ecr.aws/sagemaker/sagemaker-distribution@sha256:c67c9ea12dcf5faa14496248553f6b441567137a75d533d0733a7671f00cf986 \
  "docker://$test_registry/kumo-mlops-validation:3.6.1-cpu"
```

Other accounts must create their own repository and update the account, IAM and
test-resource configuration together. The workflow does not create the mirror.

The notebook verifies its actual execution role, training-job identity, image,
kernel, mounted input notebook, architecture, Python, and glibc. Each lifecycle
subprocess repeats the execution-identity check. A local process with copied
environment variables cannot qualify as a managed notebook run.

The controller publishes the job ARN from the Pipeline service response to an
immutable, attempt-specific S3 receipt. The kernel checks that receipt and
independently describes the job and its tags. The execution role does not need
permission to list other training jobs.

The `engine` scenario reuses `wheel_mlops_lifecycle.py` and the shared small training
recipe: 60 users, 1,500 seeded events, and two fits of two epochs each. Four
fresh processes run the permission negative, training, scoring, and evaluation
phases. They check two registered versions, reloads, predictions by explicit
version and moved alias, lineage, tracking, artifacts, and monitoring. The
scoring process runs after the producer's scratch and source-data directories
have been removed.

The `graph` scenario reuses the unchanged PR172 adtech fixture and the
Snowflake graph helper. It checks the schema and relationships, instruments
default rendering for sample/backend reads, exercises explicit sample previews,
and validates sample-free exports. `all` runs both scenarios in one notebook.

The graph notebook also runs the shared binary, multiclass, multilabel and
regression explanation recipes. Seven plots use actual retained training runs;
three marked deterministic plotting inputs cover layout boundaries only. All ten
plots and 30 PNG/SVG/PDF exports retain Snowflake's value, explicit-class,
text-layout and checksum checks. Both the executed notebook export and native
Studio initial/saved/reopened views run the same 800/1600px light/dark browser
color-preference matrix. Native checks are scoped to the selected notebook panel.
The explanation matrix collapses both Studio sidebars through the View menu,
then restores their prior visibility, including on failure. The narrow-viewport
check qualifies this focused notebook view, rather than a sidebar-crowded layout.
Browser preference does not change the Studio account theme. Generation failures,
malformed artifacts, GPU execution and cross-version compatibility remain separate
API/training qualification work.


## Evidence and UI

The executed notebook prints a receipt that binds its attempt, source commit,
wheel hash, source hashes, output prefix, and evidence hashes. The collector
checks the submitted code against the executed cells before accepting the
receipt. Modified files, duplicate receipts, cell errors, missing phases, and
nonzero worker exits cannot qualify.

The browser verifier reuses the graph assertions on the exported notebook,
closes the page, and opens it again. Managed MLflow UI checks use a one-use
presigned URL supplied over stdin to Playwright. The runner also needs the
scoped MLflow read/list policy; `AccessUI` alone does not authorize metric-page
metadata requests. They inspect the two fit runs,
four prediction runs, and two model versions. Drift and evaluation update the
two alias prediction runs; the checker compares their final updated metrics.
Training history checks open each metric in a fresh page, compare its UI CSV
download with recorded epochs, and inspect visible hover values and positions
against rendered axis labels.
Authentication URLs, browser sessions, and traces are
not retained. This covers the managed MLflow registry; automatic synchronization
to SageMaker Model Registry is disabled on the existing server and is not
claimed by this test.

Native Studio checks open the dedicated private JupyterLab space through a
short-lived presigned URL. Playwright uploads the validated executed notebook,
trusts its retained outputs, compares its printed receipt with the producer,
and exercises the graph's zoom, fit, layout, schema, tooltip, sample-preview,
and export controls. The producer reserves a markdown cell; Studio replaces its
text with a unique invocation marker before saving. It reopens the notebook in a
fresh browser context, then verifies the receipt and saved graph outputs again.
Studio does not run cells; this checks interactive rendering of retained outputs.
The runner creates a CPU app only when needed and stops any suite-tagged app
in this exact dedicated private space, including one left by an interrupted run.
The dedicated profile also enforces a 60-minute idle shutdown as a cancellation
fallback. A conditional S3 lease prevents overlapping GitHub/local invocations from
stopping each other's app; expired leases allow recovery after interruption.
The fixed 100 GiB private EBS space and uploaded validation notebooks persist
for inspection; stopping the app stops compute, without deleting that storage. Authentication state
passes between browser contexts in memory and is never saved to disk.

Full qualification also requires nonzero drift sensitivity, active remote-writer interruption, and
full epoch-history exports; the harness records these as outstanding. Successful
selected checks can pass while `full_qualification` remains `incomplete`.
With `--scenario engine`, `--engine-checks-only` selects notebook execution
and receipt verification. Notebook export, native MLflow UI, and native Studio
UI verification are outside that mode.

UI replay requires both private local evidence and the corresponding cloud
state. Normal completed attempts clean that state; a replay after cleanup cannot
qualify managed MLflow UI. If the producer stopped before cleanup, use:

```sh
SAGEMAKER_TEST_DOMAIN_ID=d-YOUR_TEST_DOMAIN \
python packages/clients/kumo-engine/test/sagemaker_notebook/run.py --execute \
  --ui-run /path/to/retained-evidence --producer-commit PRODUCER_SHA \
  --candidate /path/to/original-candidate.json \
  --output-dir /path/to/new-ui-result
```

UI replay does not submit a job or upload training inputs. Browser failures retain
safe post-authentication screenshots, accessibility snapshots, frontend error
categories, and completed execution results. Authentication URLs and arbitrary
frontend error messages are not retained. For older producer notebooks without
the markdown fixture, replay adds only that non-code cell to a private upload
copy, validates the original code and receipt, and records both notebook hashes.

Private local evidence includes the submitted and executed notebooks, job and
Pipeline responses, phase receipts, logs, graph outputs, and browser evidence.
GitHub uploads only an allowlisted aggregate summary; raw evidence stays on its
ephemeral runner. After collection and UI verification, cleanup removes the
attempt Pipeline, model registration, S3 job/output/model prefixes, and MLflow
artifact prefix, and soft-deletes its MLflow experiment metadata. Shared inputs
remain cached. Cleanup refuses preexisting attempt resources, foreign tags,
and active Pipelines, records failures, and fails an otherwise passing run.
On interruption, the shared runner gives the launcher time to stop the pipeline
and clean up. Actions also runs a recovery step using the attempt's local
`resources.json`. To retry cleanup from a retained attempt directory, run:

```sh
python packages/clients/kumo-engine/test/sagemaker_notebook/cleanup.py --output-dir /path/to/attempt
```

Recovery requires the dedicated SageMaker test credentials and verifies
attempt ownership before stopping jobs or removing resources. The idle
shutdown bounds unattended Studio app lifetime.

## Test resources and authentication

Configuration is in
[`config.py`](../../packages/clients/kumo-engine/test/sagemaker_notebook/config.py).
The suite uses account `926922431314`, region `us-west-2`, the existing
`kumo-test-dataplane-bucket/mlops-validation/sagemaker/` prefix,
`kumo-mlops-validation` managed MLflow server, and
`kumo-engine-sagemaker-test-execution` runtime role. Each job has a unique
`kumo-test-notebook-<attempt>` name and writes to its own prefix.

GitHub authenticates with OIDC as `kumo-engine-sagemaker-test-runner`. Its trust
accepts only this repository's `sagemaker-mlops-test` environment subject and
`sts.amazonaws.com` audience. There is no AWS access-key secret. That environment
allows only manual dispatches from `main`, requires independent
`NVIDIA/kumo-engineers` approval with `prevent_self_review` enabled, and allows
a repository admin to select **Start all waiting jobs** while deployment approval
is pending. The shared environment guard verifies the branch and reviewer settings
before the wheel build and again before AWS authentication. These server-side
settings and the IAM trust enforce access; the branch-owned preflight is
configuration lint. Other branches, wildcards and tags are rejected.

Account provisioning and IAM policy changes are administrator prerequisites
managed outside this repository. The test runner uses existing resources; it
does not create IAM roles, migrate policies, or provision the Studio domain,
user profile, or space.

The required role separation is:

- The runner may pass only `kumo-engine-sagemaker-test-pipeline`.
- The pipeline role creates notebook training jobs and may pass only
  `kumo-engine-sagemaker-test-execution`.
- The notebook/Studio execution role accesses the dedicated S3 prefixes and
  managed MLflow server; it must not create jobs or pass roles.

Account policies must limit Studio and default job instances to `ml.m5.2xlarge`;
the explicit GPU customer-model case additionally needs `ml.g5.xlarge`. Keep job
runtime to 3,600 seconds. The compiled NotebookJobStep independently requires
one instance, no retries, and the same runtime cap. These bounds do not cap
job counts or replace account quotas. Managed MLflow access should use named
read/write actions on the dedicated server rather than `sagemaker-mlflow:*`.
This document describes prerequisites, not evidence that a policy was applied.

Full UI checks require the existing `kumo-test-validation` user profile and
`kumo-test-validation-space` private space in the dedicated test domain.
Their expected settings are checked by
[`studio.py`](../../packages/clients/kumo-engine/test/sagemaker_notebook/studio.py).
Set `SAGEMAKER_TEST_DOMAIN_ID` in the GitHub environment and for local full-UI
runs. No domain identifier is committed to source. Local credentials need
scoped access independently; the environment-only OIDC role does not grant
SSO identities additional access.

The permission negative uses an existing readable sentinel at
`mlops-validation/sagemaker-denied/README.txt` and requires an actual provider
write denial. This dedicated sibling prefix is outside the execution role's
writable prefix. Launcher readability proves the object exists; the notebook's
write attempt proves denial. A missing object or local permission failure is
not a pass.

## Running

Install host tools into a dedicated virtual environment:

```sh
python3.11 -m venv /tmp/kumo-sagemaker-runner
/tmp/kumo-sagemaker-runner/bin/pip install \
  -r packages/clients/kumo-engine/test/sagemaker_notebook/requirements.txt
npm ci --prefix packages/clients/kumo-engine/test/snowflake_notebook/browser
node packages/clients/kumo-engine/test/snowflake_notebook/browser/node_modules/playwright/cli.js install chromium
```

Commit the exact test inputs before execution. GitHub builds the complete wheel
from the dispatched `github.sha`, downloads that same run’s artifact, and generates
a private runtime manifest with its source, filename, SHA256 and version. It does
not select a historical build or require a committed pin update. The fixture
manifest is `packages/clients/kumo-engine/test/pr172/inputs.json`.

Locally, build the wheel from the current checkout and generate the same manifest:

```sh
packages/clients/kumo-engine/scripts/build_wheel.sh --output-dir /tmp/kumo-wheel
python packages/clients/kumo-engine/test/sagemaker_notebook/candidate.py \
  --wheel /tmp/kumo-wheel/*.whl --source-ref "$(git rev-parse HEAD)" \
  --output /tmp/kumo-sagemaker-candidate.json
```

```sh
AWS_PROFILE=<authorized-test-profile> SAGEMAKER_TEST_DOMAIN_ID=<test-domain-id> \
  /tmp/kumo-sagemaker-runner/bin/python \
  packages/clients/kumo-engine/test/sagemaker_notebook/run.py \
  --execute --scenario all \
  --candidate /tmp/kumo-sagemaker-candidate.json \
  --wheel /path/to/built.whl \
  --fixture /path/to/pr172-inputs-v1.tar.gz \
  --output-dir /tmp/kumo-sagemaker-attempt-unique
```

Omit `--execute` to inspect the configuration without contacting AWS. The output
directory must be new. Omit wheel or fixture paths only after their verified
contents have been cached. GitHub's **SageMaker notebook platform checks**
workflow invokes this same command with OIDC credentials and uploads only an allowlisted aggregate summary. Raw notebook outputs, browser
evidence, identities, and cloud API responses remain local to the ephemeral job.
Use a local run to inspect private evidence.

## Validation status

Offline evidence/launch regressions verify the actual SDK-generated training
request and reject substituted notebook evidence. Passing them does not verify
AWS permissions, managed MLflow compatibility, native Studio behavior, or a live
notebook execution. Live qualification must be established from private local evidence or a successful
current-head Actions run; it has not yet been established for this branch.

Actions validates the built wheel’s metadata before assuming AWS credentials.
Execution rejects a runtime manifest whose `build.source_commit` does not match
the committed product sources. Historical or mixed-source candidates cannot qualify.
The 150-minute job budget covers the bounded notebook, browser, startup,
shutdown, and 10-minute terminal cleanup wait. Offline harness regressions can
run locally without cloud credentials; automatic platform-regression CI remains
a separate follow-up.

The runner and isolated kernel requirements are generated hash locks. Edit their `.in` files
and run `python packages/clients/kumo-engine/test/sagemaker_notebook/compile_requirements.py`
with uv 0.13.7. Actions install the runner tools with `--require-hashes`.
The candidate wheel is selected separately by its verified hash. Its `[sagemaker]`
dependencies are resolved from PyPI against the packages already in the image.
`pip check` validates the installed dependencies.

Notebook Jobs retain the installed 3,600-second limit. Bootstrap records one
3,000-second work deadline shared by staging, installation, kernel graph work and all
lifecycle phases. Asset downloads share a 300-second staging cap, use bounded
connect/read timeouts and check remaining time between chunks. A wall-clock
interrupt covers the entire staging loop, including a read that keeps receiving
bytes without completing. Each installation retains its 1,200-second cap and each
lifecycle phase its 900-second cap, reduced when less work time remains.
Subprocess limits are capped by the remaining budget; a kernel
timer also interrupts work at that deadline. The timer is removed before the
final evidence upload, reserving ten minutes of the job limit for publication
and framework overhead. The controller allows 4,500 seconds from submission: the extra 900 seconds cover
Pipeline scheduling, job startup and terminal-result propagation, rather than
extending notebook execution. `Client.wait` enforces this deadline. Actions allows
150 minutes for managed UI checks and cleanup.

Native Studio save verification adds a unique markdown edit absent from the
uploaded notebook, observes the dirty state, saves, and requires that edit after
reopening in a fresh browser context.

Explanation figures use a scoped Matplotlib `default` style so provider rcParams
do not change the baseline; the original notebook style is restored afterward.
Text bounds and overlapping labels remain strict checks.

Cohort plots retain the plotting API's default figure size, including the
long-label boundary example. Overlap checks compare rotated text outlines;
upright bounding boxes alone can overlap when the labels themselves are apart.

PDF exports use scoped TrueType font embedding to preserve Unicode class titles
as searchable text instead of unextractable Type 3 glyph paths.


## Customer model lifecycle

Use `--scenario engine --engine-checks-only --workload PATH` to run a committed
customer workload in the managed notebook kernel. The module declares one
literal top-level `PHASES` tuple/list and implements
[the shared workload interface](mlops-validation.md#customer-models-and-kumo-pytorch).
The client reads phase declarations without importing customer dependencies.
Customer modules cannot use built-in helper basenames. Their committed bytes
and SHA-256 are recorded alongside the notebook sources.

Pass each additional installed dependency with `--workload-wheel PATH`.
The candidate Engine wheel bundles `kumo.pytorch` and DiskGraph. The launcher
installs the `pytorch` extra for customer workloads. Admission uses the same
[dependency checks as Databricks](databricks-notebook-tests.md#customer-model-lifecycle),
including normalized installation paths and cross-dependency conflicts.
Initialization installs these wheels with the Engine product, separately from
locked kernel tools, and retains `pip check` and installed-wheel identity checks.

```sh
python packages/clients/kumo-engine/test/sagemaker_notebook/run.py \
  --execute --scenario engine --engine-checks-only \
  --candidate /absolute/path/candidate.json \
  --wheel /absolute/path/kumo_engine-CANDIDATE.whl \
  --workload packages/clients/kumo-engine/test/wheel_mlops_pytorch.py \
  --output-dir /tmp/sagemaker-customer-model-001
```

The permission prerequisite runs before the workload's selected phases. Each
worker verifies the actual notebook job/role, candidate Engine checksum and
workload hash. Producer scratch is removed before recovery. Evidence readback
requires every declared phase, successful worker exits, matching installed
wheels and source identity. Existing attempt-owned model, experiment, Pipeline
and storage cleanup applies; shared caches are retained.

Engine-only checks do not stage the graph fixture or import browser/export
verification tools. They establish execution coverage and leave notebook-export,
native Studio and native MLflow UI qualification unverified.



In Actions, select `workload=pytorch`, `scenario=engine` and
`engine_checks_only=true`. The dispatch uses the bundled Engine wheel. Published phase results include
`platform-prerequisite`, `train` and `reload`.

## Shared CPU/GPU customer-model test

Use the [platform matrix](mlops-validation.md#cpu-and-gpu-platform-matrix) to run
this same workload alongside Databricks and Snowflake. The GPU profile selects
`ml.g5.xlarge`, the official Distribution 3.6.1 GPU image, and the shared CUDA
PyTorch dependency. Its immutable image digest is
`sha256:210e9ad32983c8a3837e0f935fbe127b04fed5339f19750416c8c43179d430ae`.
The public manifest and the digest-preserving copy in the existing dedicated
ECR repository were verified on 2026-11-21. The execution role and notebook
identity checks stay the same. GPU quota and the dedicated job-role policies
must permit the selected instance. No instance or image fallback is allowed.
