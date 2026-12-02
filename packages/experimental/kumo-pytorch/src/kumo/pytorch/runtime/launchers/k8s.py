# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Feeders as bare pods (``restartPolicy: Never``); labels are pod labels.

Talks to the API server through ``kubectl`` with an explicit ``--context`` on every call,
so it never acts on whatever context happens to be current; inside a pod with no context
given, it uses the pod's service account (in-cluster). A pod reports its own IP through the
downward API (``KUMO_ADVERTISE``); the feeder never learns it from the launcher.

Platform detail (image, node selector, tolerations, service account, volumes) can come
from a pod template: a Pod manifest whose ``feeder`` container (or first) gets the
feeder's command, environment, data volume and resource requests.
"""

from __future__ import annotations

import copy
import json
import os
import re
import subprocess
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from kumo.pytorch.runtime.cluster import (
    PYTHON,
    FeederLabels,
    FeederSpec,
    LaunchEvent,
    LaunchHandle,
)

JOB = "kumo.ai/job-id"
SLOT = "kumo.ai/slot"
INCARNATION = "kumo.ai/incarnation"
_LABEL_VALUE = re.compile(r"^(([A-Za-z0-9][-A-Za-z0-9_.]*)?[A-Za-z0-9])?$")

JSONObject = dict[str, object]


@dataclass(frozen=True)
class HostPath:
    """A node directory mounted into the feeder: local NVMe, or a dev box's checkout."""

    name: str
    path: str
    mount: str


def pod_name(labels: FeederLabels) -> str:
    """DNS-1123: lowercase alphanumerics and '-', at most 63 characters."""
    job = re.sub(r"[^a-z0-9-]", "-", labels.job_id.lower()).strip("-")
    return f"kumo-feeder-{job}"[:48].rstrip("-") + f"-{labels.slot}-{labels.incarnation}"


def load_pod_template(template: str | Mapping[str, object]) -> JSONObject:
    """A Pod manifest from a YAML or JSON file, or as given."""
    if isinstance(template, Mapping):
        return copy.deepcopy(dict(template))
    import yaml  # optional dependency: only pod templates read from a file need it

    loaded = yaml.safe_load(Path(template).read_text())
    if not isinstance(loaded, Mapping) or not isinstance(loaded.get("spec"), Mapping):
        raise ValueError(f"pod template {template} is not a Pod manifest with a spec")
    return dict(loaded)


class K8sLauncher:
    """``launch`` returns once the API server accepted the pods."""

    start_timeout = 300.0

    def __init__(
        self,
        *,
        image: str | None = None,
        context: str | None = None,
        pod_template: str | Mapping[str, object] | None = None,
        namespace: str | None = None,
        kubeconfig: str | None = None,
        python: str = "python",
        data_root: str = "/data",
        workdir: str | None = None,
        node_selector: Mapping[str, str] | None = None,
        host_network: bool = False,
        host_paths: Sequence[Mapping[str, str]] = (),
        env: Mapping[str, str] | None = None,
        memory: str | None = None,
    ) -> None:
        if not context and not os.environ.get("KUBERNETES_SERVICE_HOST"):
            raise ValueError("K8sLauncher needs an explicit kube context outside a pod")
        self.template = load_pod_template(pod_template) if pod_template is not None else None
        metadata = (self.template or {}).get("metadata") or {}
        self.image = image or self._template_container().get("image")
        if not self.image:
            raise ValueError("K8sLauncher needs an image, given or in the pod template")
        self.context = context
        self.namespace = namespace or metadata.get("namespace") or "default"  # type: ignore[union-attr]
        self.kubeconfig = kubeconfig
        self.python = python
        self.data_root = data_root
        self.workdir = workdir
        self.node_selector = dict(node_selector or {})
        self.host_network = host_network
        self.host_paths = [HostPath(**dict(item)) for item in host_paths]
        self.env = dict(env or {})
        self.memory = memory

    def _template_container(self) -> JSONObject:
        containers = list((self.template or {}).get("spec", {}).get("containers") or [])  # type: ignore[union-attr]
        named = [c for c in containers if c.get("name") == "feeder"]
        return dict((named or containers or [{}])[0])

    def _kubectl(self, *args: str, stdin: str | None = None) -> str:
        command = ["kubectl", "--namespace", self.namespace]
        if self.context:
            command += ["--context", self.context]
        if self.kubeconfig:
            command += ["--kubeconfig", self.kubeconfig]
        done = subprocess.run(
            [*command, *args], input=stdin, capture_output=True, text=True, check=False
        )
        if done.returncode != 0:
            raise RuntimeError(f"kubectl {' '.join(args)} failed: {done.stderr.strip()}")
        return done.stdout

    def manifest(self, spec: FeederSpec) -> JSONObject:
        labels = spec.labels
        if not _LABEL_VALUE.match(labels.job_id) or len(labels.job_id) > 63:
            raise ValueError(f"job id {labels.job_id!r} is not a valid label value")
        command = [self.python if part == PYTHON else part for part in spec.command]
        address = "status.hostIP" if self.host_network else "status.podIP"
        mounts: list[JSONObject] = [{"name": "data", "mountPath": self.data_root}]
        volumes: list[JSONObject] = [{"name": "data", "emptyDir": {}}]
        for item in self.host_paths:
            mounts.append({"name": item.name, "mountPath": item.mount})
            volumes.append({"name": item.name, "hostPath": {"path": item.path}})
        template = copy.deepcopy(self.template or {"spec": {}})
        base = self._template_container()
        requests = {**(base.get("resources") or {}).get("requests", {}), "cpu": str(spec.resources.cpus)}  # type: ignore[union-attr]
        memory = spec.resources.memory or self.memory
        if memory:
            requests["memory"] = memory
        container: JSONObject = {
            **base,
            "name": "feeder",
            "image": self.image,
            "command": [*command, "--data-root", f"{self.data_root}/{labels.name()}"],
            "env": [
                *(base.get("env") or []),  # type: ignore[misc]
                {"name": "KUMO_ADVERTISE", "valueFrom": {"fieldRef": {"fieldPath": address}}},
                *({"name": key, "value": value} for key, value in {**self.env, **spec.env}.items()),
            ],
            "resources": {**(base.get("resources") or {}), "requests": requests},  # type: ignore[dict-item]
            "volumeMounts": [*(base.get("volumeMounts") or []), *mounts],  # type: ignore[misc]
        }
        container.pop("args", None)
        if self.workdir:
            container["workingDir"] = self.workdir
        pod_spec: JSONObject = dict(template["spec"])  # type: ignore[arg-type]
        pod_spec.update({
            "restartPolicy": "Never",
            "containers": [container],
            "volumes": [*(pod_spec.get("volumes") or []), *volumes],  # type: ignore[misc]
        })
        pod_spec.setdefault("terminationGracePeriodSeconds", 10)
        if self.node_selector:
            pod_spec["nodeSelector"] = {**(pod_spec.get("nodeSelector") or {}), **self.node_selector}  # type: ignore[dict-item]
        if self.host_network:
            pod_spec["hostNetwork"] = True
            pod_spec["dnsPolicy"] = "ClusterFirstWithHostNet"
        metadata = template.get("metadata") or {}
        return {
            "apiVersion": "v1",
            "kind": "Pod",
            "metadata": {
                "name": pod_name(labels),
                "labels": {
                    **(metadata.get("labels") or {}),  # type: ignore[union-attr]
                    "app.kubernetes.io/name": "kumo-feeder",
                    JOB: labels.job_id,
                    SLOT: str(labels.slot),
                    INCARNATION: str(labels.incarnation),
                },
            },
            "spec": pod_spec,
        }

    def launch(self, specs: Sequence[FeederSpec]) -> list[LaunchHandle]:
        items = [self.manifest(spec) for spec in specs]
        self._kubectl("create", "-f", "-", stdin=json.dumps({"apiVersion": "v1", "kind": "List", "items": items}))
        return [
            LaunchHandle(str(item["metadata"]["name"]), spec.labels)  # type: ignore[index]
            for item, spec in zip(items, specs, strict=True)
        ]

    def _pods(self, selector: str) -> list[JSONObject]:
        return list(json.loads(self._kubectl("get", "pods", "-l", selector, "-o", "json"))["items"])

    def _pod(self, name: str) -> JSONObject | None:
        found = json.loads(self._kubectl("get", "pods", "--field-selector", f"metadata.name={name}", "-o", "json"))
        return found["items"][0] if found["items"] else None

    def alive(self, handle: LaunchHandle) -> bool:
        pod = self._pod(handle.id)
        return pod is not None and pod["status"].get("phase") in ("Pending", "Running")  # type: ignore[union-attr]

    def stop(self, handles: Sequence[LaunchHandle]) -> None:
        if handles:
            self._kubectl("delete", "pod", "--ignore-not-found", "--wait=false", *[h.id for h in handles])

    def find(self, job_id: str) -> list[LaunchHandle]:
        """Every pod labelled with the job, finished ones too: a bare pod outlives its exit."""
        return [
            LaunchHandle(
                str(pod["metadata"]["name"]),  # type: ignore[index]
                FeederLabels(
                    job_id,
                    int(pod["metadata"]["labels"][SLOT]),  # type: ignore[index]
                    int(pod["metadata"]["labels"][INCARNATION]),  # type: ignore[index]
                ),
            )
            for pod in self._pods(f"{JOB}={job_id}")
        ]

    def events(self, handles: Sequence[LaunchHandle]) -> Iterator[LaunchEvent]:
        """One poll of the pods: unschedulable, running, evicted, exited (with OOMKilled)."""
        if not handles:
            return
        by_name = {handle.id: handle for handle in handles}
        for pod in self._pods(f"{JOB}={handles[0].labels.job_id}"):
            handle = by_name.get(str(pod["metadata"]["name"]))  # type: ignore[index]
            event = None if handle is None else _event(handle, pod["status"])  # type: ignore[arg-type]
            if event is not None:
                yield event


def _event(handle: LaunchHandle, status: Mapping[str, object]) -> LaunchEvent | None:
    """A pod that is scheduled but not yet running (pulling its image) has no event."""
    phase = status.get("phase")
    if status.get("reason") == "Evicted":
        return LaunchEvent(handle, "evicted", str(status.get("message", "")))
    for condition in status.get("conditions", []) or []:  # type: ignore[union-attr]
        if condition.get("reason") == "Unschedulable":
            return LaunchEvent(handle, "unschedulable", str(condition.get("message", "")))
    if phase in ("Succeeded", "Failed"):
        detail = ""
        for container in status.get("containerStatuses", []) or []:  # type: ignore[union-attr]
            terminated = container.get("state", {}).get("terminated")
            if terminated:
                detail = f"{terminated.get('reason', '')} exit {terminated.get('exitCode')}"
        return LaunchEvent(handle, "exited", detail.strip())
    return LaunchEvent(handle, "running", "") if phase == "Running" else None
