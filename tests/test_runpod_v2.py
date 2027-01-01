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
from test_learning import FOUR_A40
from test_multilabel_preparation import CATALOG, companion, head_recipe
from test_runpod import recipe


def render(manifest):
    staged = {"run_id": manifest["recipe"]["run_id"], "sha256": "b" * 64,
              "manifest_identity": runpod_config.manifest_identity(manifest),
              "uri": manifest["recipe"]["artifacts"]["root_uri"] + "/inputs/bundle.tar"}
    return runpod_config.pod_request(manifest, "ghcr.io/owner/trainer@sha256:" + "c" * 64, staged)


@pytest.fixture
def request_contract():
    return render({"recipe": recipe(), "code_commit": "a" * 40})


@pytest.fixture
def four_gpu_manifest():
    config = head_recipe()
    config = {**json.loads(FOUR_A40.read_bytes()), "dataset": config["dataset"]}
    companion(config["dataset"], CATALOG, [])
    config["run_id"] = "four-gpu-test"
    return {"run_id": config["run_id"], "recipe": config, "code_commit": "a" * 40}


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
    assert "NCCL_P2P_DISABLE" not in request_contract["env"]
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


def test_four_a40_request_and_whole_pod_ceiling(four_gpu_manifest, tmp_path):
    request = render(four_gpu_manifest)
    assert request["gpuCount"] == 4
    observed = []
    def respond(req):
        if req.url.path == "/v2/pods" and req.method == "GET":
            return httpx.Response(200, json=page([]))
        if req.method == "POST":
            observed.append(json.loads(req.content))
        return httpx.Response(200, json=pod(name=request["name"], gpu={"id": "NVIDIA A40", "count": 4}, cost=2.40))
    result = runpod_cli.launch_pod(four_gpu_manifest, request, tmp_path, client(respond))
    assert len(observed) == 1
    assert observed[0]["cloud"] == "SECURE"
    assert observed[0]["env"]["NCCL_P2P_DISABLE"] == "1"
    assert observed[0]["gpu"] == {"id": "NVIDIA A40", "count": 4, "minRamPerGpu": 48, "minVcpuCountPerGpu": 8}
    assert result["pod"]["gpuCount"] == 4
    assert result["pod"]["costPerHr"] == 2.40


@pytest.mark.parametrize("section,key,value", [
    ("execution", "gpu_count", True), ("execution", "gpu_count", 4.0), ("execution", "gpu_count", "4"),
    ("execution", "gpu_type", "NVIDIA H100"), ("execution", "cloud_type", "COMMUNITY"),
    ("training", "batch_size", 8), ("training", "batch_size", 4.0), ("training", "micro_batch_size", True),
    ("training", "micro_batch_size", 2), ("training", "method", "bf16"),
    ("pricing", "compute_hour_usd", 2.41), ("pricing", "estimated_hours", 17),
    ("pricing", "disk_hour_usd", float("nan")), ("pricing", "compute_hour_usd", True),
])
def test_only_reviewed_four_gpu_policy_can_render(four_gpu_manifest, section, key, value):
    four_gpu_manifest["recipe"][section][key] = value
    with pytest.raises(ValueError):
        render(four_gpu_manifest)


def test_four_gpu_requires_companion_pins(four_gpu_manifest):
    del four_gpu_manifest["recipe"]["dataset"]["lens_supervision"]
    with pytest.raises(ValueError, match="supervision pins"):
        render(four_gpu_manifest)


@pytest.mark.parametrize("permanent", [False, True])
def test_locked_launch_journal_retries_only_the_local_write(four_gpu_manifest, tmp_path, monkeypatch, permanent):
    adapter = Mock()
    adapter.list.return_value = []
    adapter.create.return_value = {"id": "pod1"}
    adapter.get.return_value = {"id": "pod1", "gpuCount": 4, "costPerHr": 2.36, "machine": {"secureCloud": True}}
    monkeypatch.setattr(runpod_cli.time, "sleep", Mock())
    write = Mock(side_effect=PermissionError() if permanent else [PermissionError(), None, None])
    monkeypatch.setattr(runpod_cli, "write_json", write)
    args = four_gpu_manifest, render(four_gpu_manifest), tmp_path, adapter
    if permanent:
        with pytest.raises(PermissionError):
            runpod_cli.launch_pod(*args)
        adapter.stop.assert_called_once_with("pod1")
        assert write.call_count == 4
    else:
        assert runpod_cli.launch_pod(*args)["status"] == "created"
        adapter.stop.assert_not_called()
        assert write.call_count == 3
    adapter.create.assert_called_once()


def test_four_gpu_generation_recipe_disallowed():
    config = recipe()
    config["execution"]["gpu_count"] = 4
    with pytest.raises(ValueError, match="masked multilabel"):
        runpod_config.validate_runpod_recipe(config)


def test_four_gpu_request_must_match_prepared_count_and_reviewed_type(four_gpu_manifest, tmp_path):
    request = render(four_gpu_manifest)
    adapter = Mock()
    adapter.list.return_value = []
    with pytest.raises(ValueError, match="GPU count"):
        runpod_cli.launch_pod(four_gpu_manifest, dict(request, gpuCount=1), tmp_path, adapter)
    adapter.create.assert_not_called()
    assert not (tmp_path / "pod-launch.json").exists()
    with pytest.raises(ValueError, match="NVIDIA A40"):
        client(Mock(side_effect=AssertionError("network"))).create(dict(request, gpuTypeIds=["NVIDIA H100"]))


@pytest.mark.parametrize("count,cost,guard", [
    (None, 2.36, "allocation"), (1, 0.59, "allocation"), ("4", 2.36, "allocation"),
    (4.0, 2.36, "allocation"), (4, "2.41", "price"),
])
def test_wrong_four_gpu_allocation_stops_pod(four_gpu_manifest, tmp_path, count, cost, guard):
    request = render(four_gpu_manifest)
    adapter = Mock()
    adapter.list.return_value = []
    adapter.create.return_value = {"id": "pod1"}
    adapter.get.return_value = {"id": "pod1", "gpuCount": count, "costPerHr": cost, "machine": {"secureCloud": True}}
    with pytest.raises(ValueError, match="GPU count|ceiling"):
        runpod_cli.launch_pod(four_gpu_manifest, request, tmp_path, adapter)
    adapter.stop.assert_called_once_with("pod1")
    assert json.loads((tmp_path / "pod-launch.json").read_text())["status"] == f"stopped_{guard}_guard"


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
