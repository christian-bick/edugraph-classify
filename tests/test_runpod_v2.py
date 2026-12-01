"""REST v2 fixtures exercise the reviewed request and existing lifecycle guards."""
from copy import deepcopy
import json
from unittest.mock import Mock

import httpx
import pytest

from edugraph_classify import runpod_cli, runpod_config
from edugraph_classify.providers.runpod import (
    RunpodClient, RunpodError, checked_hourly_rate, public_status, require_secure,
)
from test_runpod import recipe


@pytest.fixture
def request_contract():
    manifest = {"recipe": recipe(), "code_commit": "a" * 40}
    staged = {"run_id": manifest["recipe"]["run_id"], "sha256": "b" * 64,
              "manifest_identity": runpod_config.manifest_identity(manifest),
              "uri": manifest["recipe"]["artifacts"]["root_uri"] + "/inputs/bundle.tar"}
    return runpod_config.pod_request(manifest, "ghcr.io/owner/trainer@sha256:" + "c" * 64, staged)


def pod(**changes):
    return {"id": "pod1", "name": "reviewed-run", "status": "RUNNING", "cost": 0.49,
            "cloud": "SECURE", "image": "ghcr.io/owner/trainer@sha256:" + "c" * 64,
            "gpu": {"id": "NVIDIA A40", "count": 1}, "env": {"KEY": "resolved-secret"},
            "runtime": {"private": "ignored"}, **changes}


def client(handler):
    return RunpodClient("test-key", httpx.Client(base_url="https://api.runpod.io/v2",
                                                transport=httpx.MockTransport(handler)))


def page(pods, cursor=None):
    return {"pods": pods, "pagination": {"hasNextPage": cursor is not None, "nextCursor": cursor}}


def test_default_endpoint_is_v2():
    adapter = RunpodClient("test-key")
    assert str(adapter.client.base_url) == "https://api.runpod.io/v2/"
    adapter.client.close()


def test_reviewed_request_translates_without_losing_constraints(request_contract):
    before = deepcopy(request_contract)
    observed = []
    def respond(request):
        observed.append(request)
        return httpx.Response(201, json=pod(status="PROVISIONING"))
    result = client(respond).create(request_contract)
    request = observed[0]
    assert request.method == "POST" and request.url.path == "/v2/pods"
    assert request.headers["authorization"] == "Bearer test-key"
    assert json.loads(request.content) == {
        "name": before["name"], "cloud": "SECURE", "image": before["imageName"],
        "gpu": {"id": before["gpuTypeIds"][0], "count": 1,
                "minRamPerGpu": before["minRAMPerGPU"], "minVcpuCountPerGpu": before["minVCPUPerGPU"]},
        "disk": before["containerDiskInGb"],
        "mounts": {"persistent": {"size": before["volumeInGb"], "path": "/workspace"}},
        "entrypoint": before["dockerEntrypoint"], "cmd": before["dockerStartCmd"],
        "ports": [], "env": before["env"],
    }
    assert request_contract == before
    assert result["desiredStatus"] == "PROVISIONING"
    require_secure(result)
    assert checked_hourly_rate(result, 0.60) == 0.49
    assert public_status(result) == {
        "id": "pod1", "name": "reviewed-run", "desiredStatus": "PROVISIONING", "costPerHr": 0.49,
        "gpuCount": 1, "imageName": before["imageName"], "secureCloud": True,
    }
    assert "resolved-secret" not in json.dumps(result)
    assert "runtime" not in result


@pytest.mark.parametrize("field,value", [
    ("cloudType", "ALL"), ("cloudType", "COMMUNITY"), ("computeType", "CPU"),
    ("gpuCount", 2), ("gpuCount", True), ("gpuTypePriority", "price"),
    ("interruptible", True), ("supportPublicIp", True), ("ports", ["22/tcp"]),
    ("gpuTypeIds", []), ("gpuTypeIds", ["one", "two"]), ("gpuTypeIds", "one"),
    ("gpuTypeIds", [""]), ("gpuTypeIds", [None]),
    ("minRAMPerGPU", 0), ("minRAMPerGPU", 65537), ("minRAMPerGPU", True),
    ("minVCPUPerGPU", 4097), ("containerDiskInGb", 0), ("volumeInGb", 9),
    ("name", ""), ("imageName", None), ("volumeMountPath", "/other"),
    ("dockerEntrypoint", "python worker.py"), ("dockerStartCmd", [None]),
    ("env", []), ("env", {"KEY": None}), ("env", {1: "secret"}),
])
def test_unsupported_request_fails_before_network(request_contract, field, value):
    request_contract[field] = value
    transport = Mock(side_effect=AssertionError("must not create a Pod"))
    with pytest.raises(ValueError):
        client(transport).create(request_contract)
    transport.assert_not_called()


@pytest.mark.parametrize("payload", [None, {}, {"unknown": "secret"}])
def test_unknown_or_missing_request_fields_are_rejected(payload):
    with pytest.raises(ValueError, match="fields"):
        client(Mock(side_effect=AssertionError("network"))).create(payload)


def test_get_stop_and_terminate_use_v2_paths_and_sanitized_status():
    calls = []
    def respond(request):
        calls.append(request)
        return httpx.Response(204) if request.method == "DELETE" else httpx.Response(200, json=pod())
    adapter = client(respond)
    assert adapter.get("pod1")["machine"] == {"secureCloud": True}
    adapter.stop("pod1")
    adapter.terminate("pod1")
    assert [(r.method, r.url.path) for r in calls] == [
        ("GET", "/v2/pods/pod1"), ("POST", "/v2/pods/pod1/action"), ("DELETE", "/v2/pods/pod1")]
    assert not calls[0].url.params
    assert json.loads(calls[1].content) == {"action": "stop"}


@pytest.mark.parametrize("status", ["PROVISIONING", "STARTING", "RUNNING", "EXITED", "ERROR", "TERMINATED"])
def test_status_is_preserved(status):
    assert client(lambda r: httpx.Response(200, json=pod(status=status))).get("pod1")["desiredStatus"] == status


@pytest.mark.parametrize("cloud", [None, "COMMUNITY", "ALL", True])
def test_missing_or_unapproved_cloud_fails_existing_guard(cloud):
    result = client(lambda r: httpx.Response(200, json=pod(cloud=cloud))).get("pod1")
    with pytest.raises(ValueError, match="Secure Cloud"):
        require_secure(result)


def test_cpu_pods_can_be_listed_without_gpu_details():
    result = client(lambda r: httpx.Response(200, json=page([pod(gpu=None)]))).list()
    assert result[0]["gpuCount"] is None


@pytest.mark.parametrize("body", [None, [], {}, {"id": "pod1"}, pod(name=None), pod(gpu="secret")])
def test_malformed_pod_details_are_sanitized(body):
    with pytest.raises(RunpodError, match="body suppressed") as error:
        client(lambda r: httpx.Response(200, json=body)).get("pod1")
    assert "secret" not in str(error.value)


def test_list_follows_opaque_cursors_and_launch_guard_checks_later_page(tmp_path):
    requests = []
    cursor = "opaque+cursor/with?reserved=&characters"
    def respond(request):
        requests.append(request)
        assert request.method == "GET"
        assert request.url.params["includeClusterPods"] == "true"
        if len(requests) == 1:
            assert "cursor" not in request.url.params
            return httpx.Response(200, json=page([pod(name="unrelated")], cursor))
        assert request.url.params["cursor"] == cursor
        return httpx.Response(200, json=page([pod(id="pod2", name="run--recovery", status="STARTING")]))
    with pytest.raises(ValueError, match="already exists"):
        runpod_cli.launch_pod({"run_id": "run"}, {"name": "run"}, tmp_path, client(respond))
    assert len(requests) == 2
    assert not (tmp_path / "pod-launch.json").exists()


@pytest.mark.parametrize("body", [
    [], {}, {"pods": None}, {"pods": []}, {"pods": [], "pagination": None},
    {"pods": [], "pagination": {"hasNextPage": False}},
    {"pods": [], "pagination": {"hasNextPage": "false", "nextCursor": None}},
    {"pods": [], "pagination": {"hasNextPage": True, "nextCursor": None}},
    {"pods": [], "pagination": {"hasNextPage": True, "nextCursor": ""}},
    {"pods": [], "pagination": {"hasNextPage": False, "nextCursor": "secret"}},
])
def test_invalid_pagination_never_becomes_an_empty_complete_list(body):
    with pytest.raises(RunpodError, match="body suppressed"):
        client(lambda r: httpx.Response(200, json=body)).list()


def test_repeated_cursor_stops_without_partial_result():
    requests = []
    def respond(request):
        requests.append(request)
        return httpx.Response(200, json=page([], "same"))
    with pytest.raises(RunpodError, match="cursor"):
        client(respond).list()
    assert len(requests) == 2


def test_invalid_json_suppresses_body_and_parse_context():
    with pytest.raises(RunpodError, match="invalid JSON") as error:
        client(lambda r: httpx.Response(200, text="resolved-secret")).list()
    assert "resolved-secret" not in str(error.value)
    assert error.value.__suppress_context__


@pytest.mark.parametrize("pod_id", [None, "", "../pod", "pod?secret=value"])
def test_invalid_id_cannot_change_request_path(pod_id):
    with pytest.raises(ValueError, match="Pod ID"):
        client(Mock(side_effect=AssertionError("network"))).get(pod_id)
