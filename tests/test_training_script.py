"""CPU-only checks for the FineWeb-Edu pretraining script.

These tests import the script, parse its CLI, and exercise schedule,
dataset, and checkpoint edge cases. They do not download FineWeb-Edu,
load the gpt-oss tokenizer, allocate the 3B model, or require a GPU.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "training" / "3b_fine_web_edu.py"


def load_training_module():
    spec = importlib.util.spec_from_file_location("fineweb_train", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


train = load_training_module()


def test_training_script_imports():
    assert callable(train.main)
    assert callable(train.parse_args)
    assert callable(train.get_lr)


def test_script_runs_from_training_directory_without_installed_package():
    """`python training/3b_fine_web_edu.py --help` must find open_mythos."""
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
        env={**__import__("os").environ, "PYTHONPATH": ""},
    )
    assert proc.returncode == 0, proc.stderr
    assert "--dry-run" in proc.stdout
    assert "Training complete" not in proc.stdout
    assert "Dry run" not in proc.stderr


def test_help_exits_without_starting_training():
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "--help"],
        cwd=ROOT / "training",
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "usage:" in proc.stdout.lower()
    combined = proc.stdout + proc.stderr
    assert "Parameters:" not in combined


def test_parse_defaults_match_original_constants():
    args = train.parse_args([])
    assert args.seq_len == 2048
    assert args.micro_batch == 4
    assert args.target_tokens == 30_000_000_000
    assert args.steps is None
    assert args.warmup_steps == 2000
    assert args.lr == pytest.approx(3e-4)
    assert args.weight_decay == pytest.approx(0.1)
    assert args.log_every == 10
    assert args.ckpt_every == 1000
    assert args.ckpt_dir == "checkpoints"
    assert args.dataset_subset == "sample-10BT"
    assert args.num_workers == 4
    assert args.device is None
    assert args.dry_run is False


def test_parse_overrides():
    args = train.parse_args(
        [
            "--seq-len",
            "128",
            "--micro-batch",
            "2",
            "--steps",
            "3",
            "--warmup-steps",
            "0",
            "--device",
            "cpu",
            "--dry-run",
            "--ckpt-dir",
            "/tmp/ckpts",
            "--dataset-subset",
            "sample-100BT",
            "--num-workers",
            "0",
        ]
    )
    assert args.seq_len == 128
    assert args.micro_batch == 2
    assert args.steps == 3
    assert args.warmup_steps == 0
    assert args.device == "cpu"
    assert args.dry_run is True
    assert args.ckpt_dir == "/tmp/ckpts"
    assert args.dataset_subset == "sample-100BT"
    assert args.num_workers == 0


@pytest.mark.parametrize(
    "argv",
    [
        ["--seq-len", "0"],
        ["--micro-batch", "-1"],
        ["--steps", "-4"],
        ["--lr", "0"],
        ["--weight-decay", "-0.1"],
        ["--device", "tpu"],
        ["--ckpt-dir", ""],
        ["--unknown-flag"],
    ],
)
def test_parse_rejects_invalid_args(argv):
    with pytest.raises(SystemExit) as exc:
        train.parse_args(argv)
    assert exc.value.code != 0


def test_dry_run_does_not_build_model_or_tokenizer(monkeypatch):
    def boom(*_args, **_kwargs):
        raise AssertionError("dry-run must not construct training objects")

    monkeypatch.setattr(train, "MythosTokenizer", boom)
    monkeypatch.setattr(train, "OpenMythos", boom)
    monkeypatch.setattr(train, "load_dataset", boom)
    train.main(["--dry-run", "--device", "cpu", "--steps", "2"])


def test_resolve_total_steps_override_and_default():
    steps, batch = train.resolve_total_steps(
        30_000_000_000, 1, 4, 64, 2048, None
    )
    assert batch == 1 * 4 * 64 * 2048
    assert steps == 30_000_000_000 // batch
    steps, batch = train.resolve_total_steps(100, 1, 4, 64, 2048, 7)
    assert steps == 7
    assert batch == 4 * 64 * 2048


def test_get_lr_warmup_zero_does_not_divide_by_zero():
    assert train.get_lr(0, 0, 10, 1.0, 0.1) == pytest.approx(1.0)
    assert train.get_lr(10, 0, 10, 1.0, 0.1) == pytest.approx(0.1)


def test_get_lr_schedule_regions():
    assert train.get_lr(0, 4, 10, 1.0, 0.1) == pytest.approx(0.0)
    assert train.get_lr(2, 4, 10, 1.0, 0.1) == pytest.approx(0.5)
    assert train.get_lr(4, 4, 10, 1.0, 0.1) == pytest.approx(1.0)
    mid = train.get_lr(7, 4, 10, 1.0, 0.1)
    assert 0.1 < mid < 1.0
    assert train.get_lr(10, 4, 10, 1.0, 0.1) == pytest.approx(0.1)
    assert train.get_lr(4, 4, 4, 1.0, 0.1) == pytest.approx(0.1)


def test_list_ckpts_missing_and_sorted(tmp_path):
    assert train._list_ckpts(str(tmp_path / "missing")) == []
    (tmp_path / "step_0000002.pt").write_bytes(b"b")
    (tmp_path / "step_0000001.pt").write_bytes(b"a")
    (tmp_path / "notes.txt").write_text("nope")
    (tmp_path / "step_0000003.pt.tmp").write_bytes(b"tmp")
    listed = train._list_ckpts(str(tmp_path))
    assert [Path(p).name for p in listed] == ["step_0000001.pt", "step_0000002.pt"]


def test_checkpoint_roundtrip_and_keep_last_zero(tmp_path):
    model = torch.nn.Linear(3, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss = model(torch.ones(1, 3)).sum()
    loss.backward()
    optimizer.step()

    train.save_checkpoint(
        model, optimizer, 1, {"dim": 3}, 11, str(tmp_path), False, True, keep_last=3
    )
    train.save_checkpoint(
        model, optimizer, 2, {"dim": 3}, 11, str(tmp_path), False, True, keep_last=3
    )
    assert [Path(p).name for p in train._list_ckpts(str(tmp_path))] == [
        "step_0000001.pt",
        "step_0000002.pt",
    ]

    restored = torch.nn.Linear(3, 2)
    restored_opt = torch.optim.AdamW(restored.parameters(), lr=1e-3)
    latest = train._list_ckpts(str(tmp_path))[-1]
    step = train.load_checkpoint(restored, restored_opt, latest, False)
    assert step == 2
    for key, value in model.state_dict().items():
        assert torch.equal(value, restored.state_dict()[key])

    train.save_checkpoint(
        model, optimizer, 3, {"dim": 3}, 11, str(tmp_path), False, True, keep_last=0
    )
    # keep_last=0 used to mean "keep everything" because [:-0] is empty.
    # It now keeps only the checkpoint that was just written.
    assert [Path(p).name for p in train._list_ckpts(str(tmp_path))] == ["step_0000003.pt"]


def test_non_master_does_not_write_checkpoint(tmp_path):
    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    train.save_checkpoint(
        model, optimizer, 1, {}, 4, str(tmp_path), False, False
    )
    assert train._list_ckpts(str(tmp_path)) == []


class _CharTokenizer:
    def encode(self, text: str) -> list[int]:
        return [ord(ch) % 50 + 1 for ch in text]


class _FakeStream:
    def __init__(self, rows):
        self.rows = rows

    def shard(self, num_shards, index):
        return self

    def __iter__(self):
        return iter(self.rows)


def test_dataset_cycles_after_shard_exhaustion(monkeypatch):
    rows = [{"text": "abcdefghij"}, {"text": ""}, {"id": 1}]
    monkeypatch.setattr(train, "load_dataset", lambda *a, **k: _FakeStream(rows))
    dataset = train.FineWebEduDataset(_CharTokenizer(), seq_len=4, subset="sample-10BT", rank=0, world_size=1)
    iterator = iter(dataset)
    first = [next(iterator) for _ in range(4)]
    assert len(first) == 4
    for x, y in first:
        assert x.shape == (4,)
        assert y.shape == (4,)
        assert torch.equal(y[:-1], x[1:])


def test_dataset_empty_shard_raises(monkeypatch):
    monkeypatch.setattr(train, "load_dataset", lambda *a, **k: _FakeStream([{"text": ""}]))
    dataset = train.FineWebEduDataset(_CharTokenizer(), seq_len=4, subset="sample-10BT", rank=0, world_size=1)
    with pytest.raises(RuntimeError, match="produced no training tokens"):
        next(iter(dataset))


def test_package_exports_tokenizer_helpers():
    import open_mythos

    assert "load_tokenizer" in open_mythos.__all__
    assert "get_vocab_size" in open_mythos.__all__
    assert callable(open_mythos.load_tokenizer)
    assert callable(open_mythos.get_vocab_size)


def test_training_requirements_declare_transformers_and_not_pypi_open_mythos():
    text = (ROOT / "training" / "requirements.txt").read_text()
    reqs = [
        line.strip()
        for line in text.splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    assert any(line.startswith("transformers") for line in reqs)
    assert not any(line.split("=")[0].strip() == "open-mythos" for line in reqs)
