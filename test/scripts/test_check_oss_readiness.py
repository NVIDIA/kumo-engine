# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import shutil
import subprocess
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CHECK_OSS_READINESS = REPO_ROOT / "scripts" / "check_oss_readiness.sh"
CHILD_CHECKS = (
    ("check_public_references.py", "KUMO_TEST_PUBLIC_STATUS"),
    ("check_dead_code.sh", "KUMO_TEST_DEAD_STATUS"),
)


def test_workflow_tests_its_own_revision_before_scanning_the_pr_head() -> None:
    workflow = yaml.safe_load(
        (REPO_ROOT / ".github/workflows/oss-readiness.yml").read_text())
    steps = workflow["jobs"]["repository-checks"]["steps"]
    checkouts = [(index, step) for index, step in enumerate(steps)
                 if step.get("uses", "").startswith("actions/checkout@")]
    (test_index, test_checkout), (scan_index, scan_checkout) = checkouts

    # A newer workflow can name tests that do not exist on an older PR head.
    assert test_checkout["with"]["ref"] == "${{ github.sha }}"
    for name in ("Test repository readiness checks",
                 "Test the Engine runner pool without AWS"):
        index = next(i for i, step in enumerate(steps) if step["name"] == name)
        assert test_index < index < scan_index

    assert scan_checkout["if"] == "github.event_name == 'pull_request'"
    assert scan_checkout["with"]["ref"] == (
        "${{ github.event.pull_request.head.sha }}")
    assert scan_checkout["with"]["persist-credentials"] is False
    assert scan_checkout["with"]["fetch-depth"] == 0
    assert scan_index < next(
        i for i, step in enumerate(steps)
        if step["name"] == "Check public references and all configured Python code")


def _test_scripts(tmp_path: Path) -> tuple[Path, Path, dict[str, str]]:
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    wrapper = scripts / "check_oss_readiness.sh"
    shutil.copy2(CHECK_OSS_READINESS, wrapper)

    for name, status_variable in CHILD_CHECKS:
        child = scripts / name
        child.write_text(
            "#!/usr/bin/env bash\n"
            "printf '%s|%s\\n' \"${0##*/}\" \"$*\" >> \"$KUMO_OSS_TEST_LOG\"\n"
            f'exit "${{{status_variable}:-0}}"\n',
            encoding="utf-8",
        )
        child.chmod(0o755)

    log = tmp_path / "calls.txt"
    environment = os.environ.copy()
    environment["KUMO_OSS_TEST_LOG"] = str(log)
    return wrapper, log, environment


def test_diff_mode_runs_every_check_after_a_failure(tmp_path: Path) -> None:
    wrapper, log, environment = _test_scripts(tmp_path)
    environment["KUMO_TEST_PUBLIC_STATUS"] = "1"

    result = subprocess.run(
        [str(wrapper), "--diff", "base", "head"],
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 1
    assert log.read_text(encoding="utf-8").splitlines() == [
        "check_public_references.py|--diff base head",
        "check_dead_code.sh|",
    ]
