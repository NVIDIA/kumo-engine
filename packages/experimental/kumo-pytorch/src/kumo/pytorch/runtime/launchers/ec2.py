# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Feeders on plain EC2 instances, one each; labels are instance tags.

An instance boots, runs ``bootstrap`` (whatever puts kumo-pytorch on it: an AMI that has it
does nothing), formats its instance-store NVMe as the feeder's data root, runs the feeder
command and powers off when it exits. A launch template carries the rest: image, instance
profile, network, volumes; its user data runs first, as bootstrap, and its instance tags
are kept. Shutdown behaviour is ``terminate``, so a feeder's
exit (shutdown, or an expired lease) frees the machine. No auto-scaling group: nothing
replaces an instance on its own.
"""

from __future__ import annotations

import base64
import shlex
from collections.abc import Iterator, Mapping, Sequence

import boto3

from kumo.pytorch.runtime.cluster import (
    PYTHON,
    FeederLabels,
    FeederSpec,
    LaunchEvent,
    LaunchHandle,
)

JOB = "kumo:job-id"
SLOT = "kumo:slot"
INCARNATION = "kumo:incarnation"
_LIVE = ["pending", "running", "stopping", "stopped"]

_USER_DATA = """#!/bin/bash
exec >/var/log/kumo-feeder.log 2>&1
set -x
{bootstrap}
disk=$(lsblk -dpno NAME,MODEL | awk '/Instance Storage/ {{print $1; exit}}')
mkdir -p {data_root}
if [ -n "$disk" ]; then mkfs.ext4 -F -q "$disk" && mount "$disk" {data_root}; fi
{cd}
{env} {command} --data-root {data_root}/{name}
echo "feeder exited with $?"
shutdown -h now
"""


class Ec2Launcher:
    """``launch`` returns once EC2 accepted the instances (state ``pending``)."""

    start_timeout = 900.0

    def __init__(
        self,
        *,
        instance_type: str,
        image_id: str | None = None,
        launch_template: str | None = None,
        subnet_id: str | None = None,
        security_group_ids: Sequence[str] = (),
        key_name: str | None = None,
        instance_profile: str | None = None,
        bootstrap: str = "",
        python: str = "python3",
        workdir: str = "",
        data_root: str = "/nvme",
        volume_gb: int = 0,
        tags: Mapping[str, str] | None = None,
        region: str | None = None,
    ) -> None:
        if image_id is None and launch_template is None:
            raise ValueError("Ec2Launcher needs an image_id or a launch_template")
        self.instance_type = instance_type
        self.image_id = image_id
        self.launch_template = launch_template
        self.subnet_id = subnet_id
        self.security_group_ids = list(security_group_ids)
        self.key_name = key_name
        self.instance_profile = instance_profile
        self.bootstrap = bootstrap
        self.python = python
        self.workdir = workdir
        self.data_root = data_root
        self.volume_gb = volume_gb
        self.tags = dict(tags or {})
        self._ec2 = boto3.client("ec2", region_name=region)
        self._template_data: tuple[str, list[dict[str, str]]] | None = None

    def _template(self) -> tuple[str, list[dict[str, str]]]:
        """The launch template's user data (shebang dropped) and instance tags; once."""
        if self.launch_template is None:
            return "", []
        if self._template_data is None:
            versions = self._ec2.describe_launch_template_versions(
                LaunchTemplateName=self.launch_template, Versions=["$Default"]
            )["LaunchTemplateVersions"]
            data = versions[0]["LaunchTemplateData"]
            script = base64.b64decode(data.get("UserData", "")).decode()
            lines = script.splitlines()
            if lines and lines[0].startswith("#!"):
                lines = lines[1:]
            tags = [
                {"Key": tag["Key"], "Value": tag["Value"]}
                for spec in data.get("TagSpecifications", [])
                if spec["ResourceType"] == "instance"
                for tag in spec["Tags"]
            ]
            self._template_data = ("\n".join(lines), tags)
        return self._template_data

    def user_data(self, spec: FeederSpec) -> str:
        command = [self.python if part == PYTHON else part for part in spec.command]
        template, _ = self._template()
        return _USER_DATA.format(
            bootstrap="\n".join(part for part in (template, self.bootstrap) if part),
            data_root=shlex.quote(self.data_root),
            cd=f"cd {shlex.quote(self.workdir)}" if self.workdir else "",
            env=" ".join(f"{key}={shlex.quote(value)}" for key, value in spec.env.items()),
            command=shlex.join(command),
            name=spec.labels.name(),
        )

    def _request(self, spec: FeederSpec) -> dict[str, object]:
        labels = spec.labels
        _, template_tags = self._template()
        merged = {
            **{tag["Key"]: tag["Value"] for tag in template_tags},
            **self.tags,
            "Name": labels.name(),
            JOB: labels.job_id,
            SLOT: str(labels.slot),
            INCARNATION: str(labels.incarnation),
        }
        tags = [{"Key": key, "Value": value} for key, value in merged.items()]
        request: dict[str, object] = {
            "MinCount": 1,
            "MaxCount": 1,
            "InstanceType": self.instance_type,
            "UserData": self.user_data(spec),
            "InstanceInitiatedShutdownBehavior": "terminate",
            "TagSpecifications": [
                {"ResourceType": "instance", "Tags": tags},
                {"ResourceType": "volume", "Tags": tags},
            ],
            "MetadataOptions": {"HttpTokens": "required", "HttpPutResponseHopLimit": 2},
        }
        if self.image_id:
            request["ImageId"] = self.image_id
        if self.launch_template:
            request["LaunchTemplate"] = {"LaunchTemplateName": self.launch_template}
        if self.subnet_id or self.security_group_ids:
            interface: dict[str, object] = {"DeviceIndex": 0}
            if self.subnet_id:
                interface["SubnetId"] = self.subnet_id
            if self.security_group_ids:
                interface["Groups"] = self.security_group_ids
            request["NetworkInterfaces"] = [interface]
        if self.key_name:
            request["KeyName"] = self.key_name
        if self.instance_profile:
            request["IamInstanceProfile"] = {"Name": self.instance_profile}
        if self.volume_gb:
            request["BlockDeviceMappings"] = [
                {"DeviceName": "/dev/sda1", "Ebs": {"VolumeSize": self.volume_gb, "VolumeType": "gp3", "DeleteOnTermination": True}}
            ]
        return request

    def launch(self, specs: Sequence[FeederSpec]) -> list[LaunchHandle]:
        handles = []
        for spec in specs:
            reply = self._ec2.run_instances(**self._request(spec))
            handles.append(LaunchHandle(reply["Instances"][0]["InstanceId"], spec.labels))
        return handles

    def _describe(self, filters: list[dict[str, object]]) -> list[dict[str, object]]:
        pages = self._ec2.get_paginator("describe_instances").paginate(Filters=filters)
        return [instance for page in pages for group in page["Reservations"] for instance in group["Instances"]]

    def alive(self, handle: LaunchHandle) -> bool:
        """Unknown counts as alive: EC2's describe calls lag ``run_instances`` (F30)."""
        try:
            found = self._describe([{"Name": "instance-id", "Values": [handle.id]}])
        except self._ec2.exceptions.ClientError:
            return True
        return not found or found[0]["State"]["Name"] in ("pending", "running")  # type: ignore[index]

    def stop(self, handles: Sequence[LaunchHandle]) -> None:
        if handles:
            self._ec2.terminate_instances(InstanceIds=[handle.id for handle in handles])

    def find(self, job_id: str) -> list[LaunchHandle]:
        found = self._describe(
            [{"Name": f"tag:{JOB}", "Values": [job_id]}, {"Name": "instance-state-name", "Values": _LIVE}]
        )
        handles = []
        for instance in found:
            tags = {tag["Key"]: tag["Value"] for tag in instance.get("Tags", [])}  # type: ignore[attr-defined]
            labels = FeederLabels(job_id, int(tags[SLOT]), int(tags[INCARNATION]))
            handles.append(LaunchHandle(str(instance["InstanceId"]), labels))
        return handles

    def events(self, handles: Sequence[LaunchHandle]) -> Iterator[LaunchEvent]:
        """One poll: state and status checks. A spot interruption notice is not visible here."""
        if not handles:
            return
        by_id = {handle.id: handle for handle in handles}
        for instance in self._describe([{"Name": "instance-id", "Values": list(by_id)}]):
            handle = by_id[str(instance["InstanceId"])]
            state = instance["State"]["Name"]  # type: ignore[index]
            reason = str(instance.get("StateReason", {}).get("Message", ""))  # type: ignore[attr-defined]
            if state == "running":
                yield LaunchEvent(handle, "running", "")
            elif state in ("shutting-down", "terminated", "stopping", "stopped"):
                yield LaunchEvent(handle, "exited", f"{state}: {reason}")
        statuses = self._ec2.describe_instance_status(InstanceIds=list(by_id))["InstanceStatuses"]
        for status in statuses:
            if status["InstanceStatus"]["Status"] == "impaired" or status["SystemStatus"]["Status"] == "impaired":
                yield LaunchEvent(by_id[status["InstanceId"]], "evicted", "status check impaired")
