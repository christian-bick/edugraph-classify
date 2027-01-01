"""Exercise communication, reporting and recovery without a Pod or external store."""
from __future__ import annotations

import json
import random
from copy import deepcopy
from datetime import timedelta
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist

from edugraph_classify import checkpoint_storage, runpod_config, runpod_worker, self_hosted_run
from edugraph_classify.learning_data import write_json
from edugraph_classify.training_group import TrainingGroup
from test_learning import FOUR_A40, renderer_factory
import test_multilabel_preparation as prep
from test_multilabel_preparation import COMMIT, HeadEngine, prepare
from test_runpod import Store
from test_runpod_lifecycle import worker, prepared


@pytest.fixture
def four_gpus(prepare, monkeypatch):
    recipe = prep.head_recipe()
    template = json.loads(FOUR_A40.read_bytes())
    assert template.pop("dataset")["release"] == recipe["dataset"]["release"]
    recipe.update(template)
    assert recipe["training"]["epochs"] == 4 and recipe["execution"]["checkpoint_steps"] == 200
    monkeypatch.setattr(prep, "head_recipe", lambda *args: recipe)
    data = prepare(golds=[*prep.GOLDS, ["Addition"]])
    assert runpod_config.load_runpod_recipe(data.run / "recipe.json") == data.config
    return data


def _check_run(rank, data, root):
    dist.init_process_group("gloo", rank=rank, world_size=4, init_method=(root / "rendezvous").as_uri(),
                            timeout=timedelta(seconds=80))
    try:
        state = torch.get_rng_state()
        runpod_worker._probe_collectives(rank, 4, torch.device("cpu"))
        assert torch.equal(state, torch.get_rng_state())
        group = TrainingGroup(dist.group.WORLD)
        store = Store(root / "store") if rank == 0 else None
        tracker = Mock()
        factory = Mock(return_value=tracker)
        random.seed(90 + rank)
        torch.manual_seed(100 + rank)
        engine = HeadEngine(data)
        engine.audit["rank"] = rank
        def execute(name, **kwargs):
            return self_hosted_run.execute_self_hosted(
                data.path, COMMIT, root / name, lambda *_: engine, factory, store,
                renderer_factory=renderer_factory, group=group, **kwargs)

        paused = execute("paused", stop_requested=lambda: rank == 0)
        assert paused["status"] == "paused" and paused["step"] == 1
        reference = paused["checkpoint"]
        if rank == 0:
            checkpoint_storage.unpack_verified(store.root / (reference["sha256"] + ".tar"),
                                               reference["sha256"], root / "resume")
        dist.barrier()
        expected = random.random(), torch.rand(3)
        engine = HeadEngine(data)
        result = execute("continued", resume=root / "resume")
        assert random.random() == expected[0]
        torch.testing.assert_close(torch.rand(3), expected[1])
        assert engine.steps == 2  # Winner reloaded on all ranks.
        assert len(engine.observed_inputs) == (4 if rank == 0 else 2)
        if rank == 0:
            assert result["step"] == 4 and result["selected_epoch"] == 1 and result["epochs_completed"] == 2
            assert factory.call_count == 2 and factory.call_args.kwargs["resume"]
            assert len(store.completions) == 1
            assert len(store.references) == 5  # Baseline, pause, epoch 1, early-stop continuation, export.
            assert json.loads((root / "continued/checkpoint/state.json").read_bytes())["phase"] == "final"
        else:
            assert result is None
            factory.assert_not_called()
        cohort = [{"id": i} for i in range(67)]
        rows = list(group.predictions(cohort, lambda row: {"owner": rank}))
        assert rows == ([{"id": i, "owner": i % 4} for i in range(67)] if rank == 0 else [])
    finally:
        dist.destroy_process_group()


def test_distributed_training_reports_once_in_original_order_and_restores_each_rank(four_gpus, tmp_path):
    torch.multiprocessing.spawn(_check_run, nprocs=4, args=(four_gpus, tmp_path))
    reports = tmp_path / "continued/reports"
    expected = [r["id"] for r in four_gpus.examples if r["split"] == "validation"]
    for phase in ("baseline", "epoch-1", "epoch-2"):
        predictions = json.loads((reports / f"{phase}-predictions.json").read_bytes())
        assert [row["id"] for row in predictions] == expected
        assert all(row["probabilities"] for row in predictions)
    assert len(json.loads((reports / "gpu-preflight.json").read_bytes())["replicas"]) == 4
    states = torch.load(tmp_path / "resume/rank-rng.pt", weights_only=True)
    assert len({str(state["python"]) for state in states}) == 4


def test_world_size_and_rank_states_are_part_of_resume_contract(four_gpus, tmp_path):
    with pytest.raises(ValueError, match="worker count"):
        self_hosted_run.execute_self_hosted(four_gpus.path, COMMIT, tmp_path, None, None, None)
    identity = self_hosted_run.resume_identity(four_gpus.manifest)
    altered = deepcopy(four_gpus.manifest)
    altered["recipe"]["execution"]["gpu_count"] = 1
    assert identity != self_hosted_run.resume_identity(altered)
    write_json(tmp_path / "state.json", {"identity": identity, "phase": "train"})
    (tmp_path / "optimizer.pt").touch()
    with pytest.raises(ValueError, match="rank RNG"):
        self_hosted_run.verify_resume(four_gpus.manifest, tmp_path)


def test_group_control_and_cuda_rng_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(dist, "get_rank", lambda group: 0)
    monkeypatch.setattr(dist, "get_world_size", lambda group: 4)
    monkeypatch.setattr(dist, "broadcast_object_list", Mock())
    def gather(value, results, **kwargs):
        results[:] = [value] * 4
    monkeypatch.setattr(dist, "gather_object", gather)
    group = TrainingGroup(object())
    assert group.broadcast(19) == 19
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_rng_state", lambda: "device state")
    setter = Mock()
    monkeypatch.setattr(torch.cuda, "set_rng_state", setter)
    group.save_rng(tmp_path)
    group.restore_rng(tmp_path)
    setter.assert_called_once_with("device state")
    torch.save([], tmp_path / "rank-rng.pt")
    with pytest.raises(ValueError, match="state count"):
        group.restore_rng(tmp_path)


def test_worker_owns_single_pod_lifecycle(worker, monkeypatch):
    config = {"execution": {"gpu_count": 4, "max_compute_hour_usd": 2.40, "completion_action": "terminate"},
              "run_id": "four", "artifacts": {"root_uri": "gs://bucket/runpod"}}
    monkeypatch.setenv("EDUGRAPH_RUN_ID", "four")
    monkeypatch.setattr(runpod_worker, "validate_runpod_recipe", lambda *_: config)
    worker.client.get.return_value.update(gpuCount=4, costPerHr=2.36)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
    def spawn(target, nprocs, args):
        assert target is runpod_worker._train_rank and nprocs == args[0] == 4
        assert args[-1]["compute_hour_usd"] == 2.36
        write_json(args[1] / "result.json", {"status": "completed"})
    monkeypatch.setattr(torch.multiprocessing, "spawn", spawn)
    assert runpod_worker.run_worker(worker.root, **worker.kwargs) == {"status": "completed"}
    worker.execute.assert_not_called()
    worker.client.terminate.assert_called_once_with("pod1")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 3)
    with pytest.raises(ValueError, match="visible CUDA"):
        runpod_worker._train_distributed(4, None, None, None, None, None, None)


@pytest.mark.parametrize("failure", [None, "broadcast", "sum", "timeout"])
def test_collective_probe_checks_values_and_bounded_wait(failure, monkeypatch, capsys):
    work = Mock()
    work.wait.return_value = failure != "timeout"
    sizes = []

    def broadcast(values, *, src, async_op):
        assert src == 0 and async_op
        sizes.append(values.numel())
        if failure == "broadcast":
            values[-1] += 1
        return work

    def reduce(values, *, async_op):
        assert async_op and torch.all(values == 1)
        values.fill_(9 if failure == "sum" else 10)
        return work

    monkeypatch.setattr(dist, "broadcast", broadcast)
    monkeypatch.setattr(dist, "all_reduce", reduce)
    if failure:
        with pytest.raises(TimeoutError if failure == "timeout" else RuntimeError, match="collective"):
            runpod_worker._probe_collectives(0, 4, "cpu")
        assert capsys.readouterr().out == ""
    else:
        runpod_worker._probe_collectives(0, 4, "cpu")
        assert sizes == [40_960, 49_152] and work.wait.call_count == 3
        event = json.loads(capsys.readouterr().out)
        assert event["event"] == "collective_preflight_complete" and event["ranks"] == 4
    for call in work.wait.call_args_list:
        assert 0 < call.kwargs["timeout"].total_seconds() <= 90


@pytest.mark.parametrize("rank", [0, 3])
def test_rank_device_and_cleanup_on_success_or_failure(rank, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(torch, "set_num_threads", Mock())
    monkeypatch.setattr(torch.cuda, "set_device", Mock())
    probe = Mock()
    monkeypatch.setattr(runpod_worker, "_probe_collectives", probe)
    for name in ("init_process_group", "new_group", "destroy_process_group"):
        monkeypatch.setattr(dist, name, Mock())
    monkeypatch.setattr(dist, "get_rank", lambda group: rank)
    monkeypatch.setattr(dist, "get_world_size", lambda group: 4)
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo")
    factory = Mock()
    monkeypatch.setattr(runpod_worker.GcsBundles, "from_environment", factory)
    execute = Mock(return_value={"status": "paused"})
    monkeypatch.setattr(runpod_worker, "execute_self_hosted", execute)
    args = rank, 4, tmp_path, tmp_path, COMMIT, tmp_path, None, Mock(), {}
    runpod_worker._train_rank(*args)
    torch.cuda.set_device.assert_called_once_with(rank)
    assert dist.init_process_group.call_args.args == ("nccl",)
    assert "timeout" not in dist.init_process_group.call_args.kwargs
    probe.assert_called_once_with(rank, 4, torch.device("cuda", rank))
    assert factory.called == (rank == 0) == (tmp_path / "result.json").exists()
    execute.side_effect = ValueError("aborted")
    with pytest.raises(RuntimeError, match="training rank failed"):
        runpod_worker._train_rank(*args)
    output = capsys.readouterr().out
    assert json.loads(output)["rank"] == rank and "aborted" not in output
    assert dist.destroy_process_group.call_count == 2
    probe.side_effect = TimeoutError("private diagnostic")
    with pytest.raises(RuntimeError, match="training rank failed"):
        runpod_worker._train_rank(*args)
    output = capsys.readouterr().out
    assert "TimeoutError" in output and "private diagnostic" not in output
    assert execute.call_count == 2 and dist.destroy_process_group.call_count == 3
