"""Thin REST Pod adapter; responses and errors never expose resolved secrets."""
from __future__ import annotations

import math
import re
from urllib.parse import urlencode
import httpx


class RunpodError(RuntimeError):
    def __init__(self, message, *, status_code=None):
        super().__init__(message)
        self.status_code = status_code


def _v2_request(request):
    """Translate the reviewed request, rejecting constraints v2 cannot preserve."""
    fields = {"name", "cloudType", "computeType", "gpuCount", "gpuTypeIds", "gpuTypePriority",
              "minRAMPerGPU", "minVCPUPerGPU", "containerDiskInGb", "volumeInGb", "volumeMountPath",
              "imageName", "interruptible", "dockerEntrypoint", "dockerStartCmd", "ports",
              "supportPublicIp", "env"}
    if not isinstance(request, dict) or set(request) != fields:
        raise ValueError("unsupported Runpod request fields")
    if (request["cloudType"] != "SECURE" or request["computeType"] != "GPU"
            or type(request["gpuCount"]) is not int or request["gpuCount"] not in (1, 4)
            or request["gpuTypePriority"] != "availability" or request["interruptible"] is not False
            or request["supportPublicIp"] is not False or request["ports"] != []):
        raise ValueError("Runpod v2 requires one or four Secure GPUs with no public ports")
    gpu_ids = request["gpuTypeIds"]
    if (not isinstance(gpu_ids, list) or len(gpu_ids) != 1
            or not isinstance(gpu_ids[0], str) or not gpu_ids[0]):
        raise ValueError("Runpod v2 requires exactly one GPU type")
    if request["gpuCount"] == 4 and gpu_ids[0] != "NVIDIA A40":
        raise ValueError("four-GPU Pods require NVIDIA A40")
    for key, minimum, maximum in (("minRAMPerGPU", 1, 65536), ("minVCPUPerGPU", 1, 4096),
                                  ("containerDiskInGb", 1, None), ("volumeInGb", 10, None)):
        value = request[key]
        if type(value) is not int or value < minimum or (maximum is not None and value > maximum):
            raise ValueError("invalid Runpod resource constraint")
    if (any(not isinstance(request[key], str) or not request[key] for key in ("name", "imageName"))
            or request["volumeMountPath"] != "/workspace"):
        raise ValueError("invalid Runpod container identity or mount")
    for key in ("dockerEntrypoint", "dockerStartCmd"):
        if not isinstance(request[key], list) or any(not isinstance(item, str) for item in request[key]):
            raise ValueError("Runpod commands must be argument arrays")
    env = request["env"]
    if not isinstance(env, dict) or any(not isinstance(key, str) or not isinstance(value, str)
                                        for key, value in env.items()):
        raise ValueError("Runpod environment must contain string entries")
    return {"name": request["name"], "cloud": "SECURE", "image": request["imageName"],
            "gpu": {"id": gpu_ids[0], "count": request["gpuCount"], "minRamPerGpu": request["minRAMPerGPU"],
                    "minVcpuCountPerGpu": request["minVCPUPerGPU"]},
            "disk": request["containerDiskInGb"],
            "mounts": {"persistent": {"size": request["volumeInGb"], "path": request["volumeMountPath"]}},
            "entrypoint": list(request["dockerEntrypoint"]), "cmd": list(request["dockerStartCmd"]),
            "ports": [], "env": dict(env)}


def _canonical_pod(pod):
    """Expose only fields used by lifecycle guards; never return environment values."""
    if (not isinstance(pod, dict)
            or any(not isinstance(pod.get(key), str) or not pod[key] for key in ("id", "name", "status"))):
        raise RunpodError("Runpod returned invalid Pod details; response body suppressed")
    gpu = pod.get("gpu")
    if gpu is not None and not isinstance(gpu, dict):
        raise RunpodError("Runpod returned invalid GPU details; response body suppressed")
    return {"id": pod["id"], "name": pod["name"], "desiredStatus": pod["status"],
            "costPerHr": pod.get("cost"), "imageName": pod.get("image"),
            "gpuCount": (gpu or {}).get("count"), "machine": {"secureCloud": pod.get("cloud") == "SECURE"}}


class RunpodClient:
    def __init__(self, api_key: str, client=None):
        self.client = client or httpx.Client(base_url="https://api.runpod.io/v2", timeout=60)
        self.headers = {"Authorization": "Bearer " + api_key}

    def call(self, method: str, path: str, payload=None):
        try:
            response = self.client.request(method, path, headers=self.headers, json=payload)
        except httpx.HTTPError:
            raise RunpodError("Runpod request failed; inspect Pod state before retrying") from None
        if response.status_code >= 400:
            raise RunpodError(f"Runpod HTTP {response.status_code}; response body suppressed", status_code=response.status_code)
        try:
            return response.json() if response.content else {}
        except ValueError:
            raise RunpodError("Runpod returned invalid JSON; response body suppressed") from None

    @staticmethod
    def path(pod_id):
        if not isinstance(pod_id, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", pod_id):
            raise ValueError("invalid Pod ID")
        return "/pods/" + pod_id

    def list(self):
        # Never silently truncate the duplicate-launch guard to the first page.
        pods, seen_cursors = [], set()
        query = {"includeClusterPods": "true"}
        while True:
            page = self.call("GET", "/pods?" + urlencode(query))
            if not isinstance(page, dict) or not isinstance(page.get("pods"), list):
                raise RunpodError("Runpod returned an invalid Pod list; response body suppressed")
            pagination = page.get("pagination")
            if (not isinstance(pagination, dict) or type(pagination.get("hasNextPage")) is not bool
                    or "nextCursor" not in pagination):
                raise RunpodError("Runpod returned invalid pagination; response body suppressed")
            pods.extend(_canonical_pod(pod) for pod in page["pods"])
            cursor = pagination["nextCursor"]
            if not pagination["hasNextPage"]:
                if cursor is not None:
                    raise RunpodError("Runpod returned inconsistent pagination; response body suppressed")
                return pods
            if not isinstance(cursor, str) or not cursor or cursor in seen_cursors:
                raise RunpodError("Runpod returned invalid pagination cursor; response body suppressed")
            seen_cursors.add(cursor)
            query["cursor"] = cursor

    def create(self, request):
        return _canonical_pod(self.call("POST", "/pods", _v2_request(request)))

    def get(self, pod_id):
        return _canonical_pod(self.call("GET", self.path(pod_id)))

    def stop(self, pod_id):
        self.call("POST", self.path(pod_id) + "/action", {"action": "stop"})

    def terminate(self, pod_id):
        self.call("DELETE", self.path(pod_id))


class RunpodPodClient(RunpodClient):
    """Keep the independently verified Pod-scoped GraphQL lifecycle contract."""
    def __init__(self, api_key, client=None):
        super().__init__(api_key, client or httpx.Client(base_url="https://api.runpod.io", timeout=60))

    def graphql(self, query, pod_id, field):
        self.path(pod_id)
        result = self.call("POST", "/graphql", {"query": query, "variables": {"id": pod_id}})
        data = result.get("data")
        if result.get("errors") or not isinstance(data, dict) or field not in data:
            raise RunpodError("Runpod GraphQL request failed; response body suppressed")
        return data[field]

    def get(self, pod_id):
        pod = self.graphql("query($id:String!){pod(input:{podId:$id}){id name desiredStatus costPerHr "
            "imageName gpuCount machine{secureCloud}}}", pod_id, "pod")
        if not isinstance(pod, dict):
            raise RunpodError("Runpod Pod details are unavailable")
        return pod

    def stop(self, pod_id):
        self.graphql("mutation($id:String!){podStop(input:{podId:$id}){id desiredStatus}}", pod_id, "podStop")

    def terminate(self, pod_id):
        self.graphql("mutation($id:String!){podTerminate(input:{podId:$id})}", pod_id, "podTerminate")


def public_status(pod):
    result = {key: pod.get(key) for key in ("id", "name", "desiredStatus", "costPerHr", "gpuCount")}
    result.update(imageName=pod.get("imageName", pod.get("image")),
                  secureCloud=(pod.get("machine") or {}).get("secureCloud"))
    return result


def require_secure(pod):
    if (pod.get("machine") or {}).get("secureCloud") is not True:
        raise ValueError("Pod is not verified as Secure Cloud")


def require_gpu_count(pod, expected):
    """Check the rendered request and live allocation against the pinned count."""
    count = pod.get("gpuCount")
    if type(count) is not int or count != expected:
        raise ValueError("Pod GPU count is missing or differs from the recipe")


def checked_hourly_rate(pod, ceiling):
    """Validate the total hourly Pod rate, which may be a currency string."""
    raw = pod.get("costPerHr")
    try:
        price = float(raw) if type(raw) in (str, int, float) else math.nan
    except ValueError:
        price = math.nan
    if not math.isfinite(price) or not 0 < price <= ceiling:
        raise ValueError("Pod rate is unavailable or exceeds the approved ceiling")
    return price
