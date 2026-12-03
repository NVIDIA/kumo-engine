# Licensing source and packages

Kumo-owned source covered by `development/tooling/scripts/license_header_policy.json` must use the NVIDIA SPDX header defined there. Apache-2.0 is the default. Generators must emit the applicable header. Do not add NVIDIA headers to unmodified third-party source; instead, record its scope and provenance in the policy.

Rust headers belong before inner crate attributes and module documentation. Shebangs, Docker parser directives, and required `"use client"` directives may precede a header.

Policy exclusions and derived-source declarations must identify existing files that need the exception. The checker rejects stale, overlapping, or repository-stamped exclusions.

Run the source and Python package checks locally with:

```bash
python development/tooling/scripts/check_license_headers.py
python development/tooling/scripts/check_python_license_metadata.py
pytest -q --confcutdir=development/tooling/scripts/tests development/tooling/scripts/tests/test_check_license_headers.py development/tooling/scripts/tests/test_python_license_metadata.py
```

Python distributions must declare their SPDX license expression and embed all applicable license and notice files. Bundled third-party source or data can require a compound expression and an artifact-scoped notice; see the [GloVe package](../packages/models/glove-6b-50d/README.md) for its data notice and build instructions.
