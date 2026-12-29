# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

import sys
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from tests import MODEL, SOURCE, TASK_MODEL_DATA
from ultralytics import YOLO
from ultralytics.cfg import get_cfg
from ultralytics.engine.exporter import Exporter
from ultralytics.engine.trainer import BaseTrainer
from ultralytics.models.yolo import classify, detect, obb, pose, segment, semantic
from ultralytics.nn.distill_model import DistillationModel
from ultralytics.nn.tasks import DetectionModel, load_checkpoint
from ultralytics.utils import ASSETS, DEFAULT_CFG, IS_RASPBERRYPI, WEIGHTS_DIR
from ultralytics.utils.torch_utils import unwrap_model


def test_func(*args, **kwargs):
    """Test function used as a callback stub to verify callback registration."""
    print("callback test passed")


def test_export(monkeypatch, tmp_path):
    """Test model exporting functionality by adding a callback and verifying its execution."""
    monkeypatch.chdir(tmp_path)
    exporter = Exporter()
    exporter.add_callback("on_export_start", test_func)
    assert test_func in exporter.callbacks["on_export_start"], "on_export_start callback not registered"
    f = exporter(model=YOLO("yolo26n.yaml").model)
    YOLO(f)(SOURCE)  # exported model inference


@pytest.mark.parametrize(
    "trainer_cls,validator_cls,predictor_cls,data,model,weights",
    [
        (
            detect.DetectionTrainer,
            detect.DetectionValidator,
            detect.DetectionPredictor,
            "coco8.yaml",
            "yolo26n.yaml",
            MODEL,
        ),
        (
            segment.SegmentationTrainer,
            segment.SegmentationValidator,
            segment.SegmentationPredictor,
            "coco8-seg.yaml",
            "yolo26n-seg.yaml",
            WEIGHTS_DIR / "yolo26n-seg.pt",
        ),
        (
            classify.ClassificationTrainer,
            classify.ClassificationValidator,
            classify.ClassificationPredictor,
            "imagenet10",
            "yolo26n-cls.yaml",
            None,
        ),
        (obb.OBBTrainer, obb.OBBValidator, obb.OBBPredictor, "dota8.yaml", "yolo26n-obb.yaml", None),
        (pose.PoseTrainer, pose.PoseValidator, pose.PosePredictor, "coco8-pose.yaml", "yolo26n-pose.yaml", None),
        (
            semantic.SemanticSegmentationTrainer,
            semantic.SemanticSegmentationValidator,
            semantic.SemanticSegmentationPredictor,
            "cityscapes8.yaml",
            "yolo26n-sem.yaml",
            None,
        ),
    ],
)
@pytest.mark.skipif(IS_RASPBERRYPI, reason="Edge devices not intended for training")
def test_task(trainer_cls, validator_cls, predictor_cls, data, model, weights):
    """Test YOLO training, validation, and prediction for various tasks."""
    overrides = {
        "data": data,
        "model": model,
        "imgsz": 32,
        "epochs": 1,
        "save": False,
        "mask_ratio": 1,
        "overlap_mask": False,
    }

    # Trainer
    trainer = trainer_cls(overrides=overrides)
    trainer.add_callback("on_train_start", test_func)
    assert test_func in trainer.callbacks["on_train_start"], "on_train_start callback not registered"
    trainer.train()

    # Validator
    cfg = get_cfg(DEFAULT_CFG)
    cfg.data = data
    cfg.imgsz = 32
    val = validator_cls(args=cfg)
    val.add_callback("on_val_start", test_func)
    assert test_func in val.callbacks["on_val_start"], "on_val_start callback not registered"
    val(model=trainer.best)

    # Predictor
    pred = predictor_cls(overrides={"imgsz": [64, 64]})
    pred.add_callback("on_predict_start", test_func)
    assert test_func in pred.callbacks["on_predict_start"], "on_predict_start callback not registered"

    # Determine model path for prediction
    model_path = weights if weights else trainer.best
    if model == "yolo26n.yaml":  # only for detection
        # Confirm there is no issue with sys.argv being empty
        with mock.patch.object(sys, "argv", []):
            result = pred(source=ASSETS, model=model_path)
            assert len(result) > 0, f"Predictor returned no results for {model}"
    else:
        result = pred(source=ASSETS, model=model_path)
        assert len(result) > 0, f"Predictor returned no results for {model}"

    # Test resume functionality
    with pytest.raises(AssertionError):
        trainer_cls(overrides={**overrides, "resume": trainer.last}).train()


@pytest.mark.parametrize("task,weight,data", TASK_MODEL_DATA)
def test_resume_incomplete(task, weight, data, tmp_path):
    """Test training resumes from an incomplete checkpoint."""
    train_args = {
        "data": data,
        "epochs": 2,
        "save": True,
        "plots": False,
        "workers": 0,
        "project": tmp_path,
        "name": task,
        "imgsz": 32,
        "exist_ok": True,
    }

    def stop_after_first_epoch(trainer):
        if trainer.epoch == 0:
            trainer.stop = True

    def disable_final_eval(trainer):
        trainer.final_eval = lambda: None

    model = YOLO(weight)
    model.add_callback("on_train_start", disable_final_eval)
    model.add_callback("on_train_epoch_end", stop_after_first_epoch)
    model.train(**train_args)
    last_path = model.trainer.last
    _, ckpt = load_checkpoint(last_path)
    assert ckpt["epoch"] == 0, "checkpoint should be resumable"

    # Resume training using the checkpoint
    resume_model = YOLO(last_path)
    resume_model.train(resume=True, **train_args)
    assert resume_model.trainer.start_epoch == resume_model.trainer.epoch == 1, "resume test failed"


def test_distill_resume(tmp_path: Path):
    """Test knowledge distillation resumes from an incomplete checkpoint."""
    overrides = {
        "data": "coco8.yaml",
        "model": "yolo26n.yaml",
        "distill_model": WEIGHTS_DIR / "yolo26s.pt",
        "imgsz": 32,
        "multi_scale": 0.5,  # vary per-batch image size to exercise dynamic distillation score splitting
        "epochs": 2,
        "save": True,
        "plots": False,
        "workers": 0,
        "project": tmp_path,
        "name": "distill",
        "exist_ok": True,
    }

    # Train for one epoch then interrupt to produce a resumable checkpoint
    trainer = detect.DetectionTrainer(overrides=overrides)

    def stop_after_first_epoch(trainer):
        if trainer.epoch == 0:
            trainer.stop = True

    trainer.final_eval = lambda: None
    trainer.add_callback("on_train_epoch_end", stop_after_first_epoch)
    trainer.train()
    _, ckpt = load_checkpoint(trainer.last)
    assert ckpt["epoch"] == 0, "checkpoint should be resumable"
    assert isinstance(ckpt["ema"], DistillationModel), "distillation EMA wraps the student model"
    assert ckpt["ema"].teacher_model is None, "teacher should be stripped from the EMA/checkpoint"
    assert ckpt["ema"].projector is not None, "the distillation projector should be persisted in the EMA checkpoint"

    overrides["resume"] = trainer.last
    trainer = detect.DetectionTrainer(overrides=overrides)
    trainer.final_eval = lambda: None
    trainer.train()
    model = unwrap_model(trainer.model)
    assert isinstance(model, DistillationModel), "resume should rebuild the DistillationModel"
    assert model.teacher_model is not None, "resume should rebuild the teacher from the distill_model path"
    assert trainer.start_epoch == trainer.epoch == 1, "resume test failed"


def test_distill_grayscale(tmp_path: Path):
    """Test knowledge distillation on a single-channel dataset (https://github.com/ultralytics/ultralytics/issues/25066)."""
    teacher = DetectionModel("yolo26n.yaml", ch=3, nc=80, verbose=False)
    teacher_path = tmp_path / "teacher.pt"
    torch.save({"model": teacher}, teacher_path)
    student = DetectionModel("yolo26n.yaml", ch=1, nc=80, verbose=False)
    student.args = SimpleNamespace(imgsz=32, dis=1.0)
    model = DistillationModel(teacher_model=teacher_path, student_model=student)
    assert isinstance(model, DistillationModel)
    assert model.teacher_model.yaml["channels"] == 1


@pytest.mark.parametrize(
    "ckpt",
    [
        {"model": OrderedDict([("a", torch.zeros(1))])},  # state_dict saved under the "model" key
        {"model": {"a": torch.zeros(1)}},  # plain-dict "model" value
        OrderedDict([("a", torch.zeros(1))]),  # bare state_dict, no "model" key
    ],
)
def test_load_checkpoint_state_dict_rejected(ckpt, tmp_path):
    """Test a state_dict checkpoint raises a clear TypeError instead of a cryptic AttributeError/KeyError."""
    weight = tmp_path / "bad.pt"
    torch.save(ckpt, weight)
    with pytest.raises(TypeError, match="supported Ultralytics checkpoint format"):
        load_checkpoint(weight)


def test_nan_recovery():
    """Test NaN loss detection and recovery during training."""
    nan_injected = [False]

    def inject_nan(trainer):
        """Inject NaN into loss during batch processing to test recovery mechanism."""
        if trainer.epoch == 1 and trainer.tloss is not None and not nan_injected[0]:
            trainer.tloss *= torch.tensor(float("nan"))
            nan_injected[0] = True

    overrides = {"data": "coco8.yaml", "model": "yolo26n.yaml", "imgsz": 32, "epochs": 3}
    trainer = detect.DetectionTrainer(overrides=overrides)
    trainer.add_callback("on_train_batch_end", inject_nan)
    trainer.train()
    assert nan_injected[0], "NaN injection failed"


def test_checkpoint_fp16_overflow(tmp_path):
    """Preserve finite checkpoint weights that exceed fp16 serialization range."""
    model, ema_model = torch.nn.Linear(2, 1), torch.nn.Linear(2, 1)
    ema_model.weight.data.fill_(1.0e5)
    trainer = object.__new__(BaseTrainer)
    trainer.model = model
    trainer.ema = SimpleNamespace(ema=ema_model, updates=1)
    trainer.optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    trainer.scaler = SimpleNamespace(get_scale=lambda: 1.0, state_dict=lambda: {})
    trainer.args = SimpleNamespace()
    trainer.metrics, trainer.fitness, trainer.best_fitness, trainer.epoch = {}, 0.0, 0.0, 0
    trainer.read_results_csv = lambda: ""
    trainer.save_period = -1
    trainer.wdir = tmp_path / "weights"
    trainer.last, trainer.best = trainer.wdir / "last.pt", trainer.wdir / "best.pt"

    assert trainer.save_model()
    model, _ = load_checkpoint(trainer.last)
    assert torch.isfinite(model.weight).all()
    assert torch.all(model.weight == 1.0e5)
    assert next(iter(ema_model.parameters())).dtype == torch.float32


@pytest.mark.parametrize("poison_model", [False, True])
def test_checkpoint_nonfinite_ema_rejected(tmp_path, poison_model):
    """Reject non-finite model/EMA states and preserve the previous valid checkpoint."""
    model, ema_model = torch.nn.Linear(2, 1), torch.nn.Linear(2, 1)
    ema_model.weight.data[0, 0] = float("inf")
    if poison_model:
        model.weight.data[0, 0] = float("nan")
    trainer = object.__new__(BaseTrainer)
    trainer.model = model
    trainer.ema = SimpleNamespace(ema=ema_model, updates=0)
    trainer.optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    trainer.scaler = SimpleNamespace(get_scale=lambda: 1.0, state_dict=lambda: {})
    trainer.args = SimpleNamespace()
    trainer.metrics, trainer.fitness, trainer.best_fitness, trainer.epoch = {}, 0.0, 0.0, 0
    trainer.read_results_csv = lambda: ""
    trainer.save_period = -1
    trainer.wdir = tmp_path / "weights"
    trainer.last, trainer.best = trainer.wdir / "last.pt", trainer.wdir / "best.pt"
    trainer.wdir.mkdir()
    trainer.last.write_bytes(b"previous-valid-checkpoint")

    with pytest.raises(RuntimeError, match="non-finite tensor state"):
        trainer.save_model()
    assert trainer.last.read_bytes() == b"previous-valid-checkpoint"


@pytest.mark.parametrize("bad_gradient", [float("nan"), float("inf")])
def test_optimizer_step_rejects_nonfinite_unscaled_gradients(bad_gradient):
    """Reject NaN/Inf gradients before optimizer or EMA state can change."""
    model = torch.nn.Linear(2, 1, bias=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.1)
    param = next(model.parameters())
    param.grad = torch.ones_like(param)
    param.grad.flatten()[0] = bad_gradient

    class FakeScaler:
        scale = 65536.0

        def __init__(self):
            self.step_calls = 0
            self.update_calls = 0

        def get_scale(self):
            return self.scale

        def unscale_(self, optimizer):
            pass

        def step(self, optimizer):
            self.step_calls += 1
            optimizer.step()

        def update(self):
            self.update_calls += 1
            self.scale *= 0.5

        def state_dict(self):
            return {"scale": self.scale}

    class FakeEMA:
        updates = 0

        def update(self, model):
            self.updates += 1

    trainer = object.__new__(BaseTrainer)
    trainer.model, trainer.optimizer = model, optimizer
    trainer.scaler, trainer.ema, trainer.epoch = FakeScaler(), FakeEMA(), 0
    before = param.detach().clone()

    assert trainer.optimizer_step() is False
    assert trainer.scaler.step_calls == 0
    assert trainer.scaler.update_calls == 1
    assert optimizer.state == {}
    assert torch.equal(param, before)
    assert trainer.ema.updates == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GradScaler state-machine test requires CUDA")
def test_cuda_scaler_rejects_repeated_unscale_injections_and_resets_state():
    """Fail closed on repeated post-unscale NaN/Inf and prove the CUDA scaler state resets."""
    model = torch.nn.Linear(2, 1, bias=False).cuda()

    class CountingSGD(torch.optim.SGD):
        step_calls = 0

        def step(self, closure=None):
            self.step_calls += 1
            return super().step(closure)

    optimizer = CountingSGD(model.parameters(), lr=0.1)
    scaler = torch.cuda.amp.GradScaler()
    trainer = object.__new__(BaseTrainer)
    trainer.model, trainer.optimizer = model, optimizer
    trainer.scaler, trainer.ema, trainer.epoch = scaler, None, 0
    param = next(model.parameters())
    before = param.detach().clone()
    original_unscale = scaler.unscale_

    for bad_gradient in (float("nan"), float("inf")):
        def unscale_then_inject(current_optimizer):
            original_unscale(current_optimizer)
            state = scaler._per_optimizer_states[id(current_optimizer)]
            assert sum(float(value.item()) for value in state["found_inf_per_device"].values()) == 0.0
            param.grad.flatten()[0] = bad_gradient

        scaler.unscale_ = unscale_then_inject
        loss = model(torch.ones(1, 2, device="cuda")).sum()
        scaler.scale(loss).backward()
        with pytest.raises(RuntimeError, match="failed to back off"):
            trainer.optimizer_step()
        assert optimizer.step_calls == 0
        assert optimizer.state == {}
        assert torch.equal(param, before)
        assert not scaler._per_optimizer_states
        scaler.unscale_ = original_unscale

    optimizer.zero_grad()
    loss = model(torch.ones(1, 2, device="cuda")).sum()
    scaler.scale(loss).backward()
    assert trainer.optimizer_step() is True
    assert optimizer.step_calls == 1
    assert torch.isfinite(param).all()


def test_optimizer_step_updates_finite_gradients():
    """Keep the ordinary finite-gradient optimizer and EMA path functional."""
    model = torch.nn.Linear(2, 1, bias=False)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    param = next(model.parameters())
    param.grad = torch.ones_like(param)
    before = param.detach().clone()

    class FakeScaler:
        step_calls = 0

        def get_scale(self):
            return 1.0

        def unscale_(self, optimizer):
            pass

        def step(self, optimizer):
            self.step_calls += 1
            optimizer.step()

        def update(self):
            pass

    class FakeEMA:
        def __init__(self):
            self.updates = 0
            self.ema = model

        def update(self, model):
            self.updates += 1

    trainer = object.__new__(BaseTrainer)
    trainer.model, trainer.optimizer = model, optimizer
    trainer.scaler, trainer.ema, trainer.epoch = FakeScaler(), FakeEMA(), 0

    assert trainer.optimizer_step() is True
    assert trainer.scaler.step_calls == 1
    assert trainer.ema.updates == 1
    assert not torch.equal(param, before)


def test_optimizer_step_stops_when_scaler_update_underflows():
    """Stop at the update that produces scale zero, before a later unsafe unscale can occur."""
    model = torch.nn.Linear(2, 1, bias=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.1)
    param = next(model.parameters())
    param.grad = torch.full_like(param, float("inf"))

    class UnderflowScaler:
        def __init__(self):
            self.scale = 1.401298464324817e-45

        def get_scale(self):
            return self.scale

        def unscale_(self, optimizer):
            pass

        def update(self):
            self.scale = 0.0

        def state_dict(self):
            return {"scale": self.scale}

    trainer = object.__new__(BaseTrainer)
    trainer.model, trainer.optimizer = model, optimizer
    trainer.scaler, trainer.ema, trainer.epoch = UnderflowScaler(), None, 0
    before = param.detach().clone()

    with pytest.raises(RuntimeError, match="failed to back off"):
        trainer.optimizer_step()
    assert optimizer.state == {}
    assert torch.equal(param, before)


@pytest.mark.parametrize("scale", [0.0, -1.0, float("nan"), float("inf")])
def test_optimizer_step_rejects_invalid_scale(scale):
    """Reject zero, negative, or non-finite scales before unscale or optimizer state can be touched."""
    model = torch.nn.Linear(2, 1, bias=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.1)
    param = next(model.parameters())
    param.grad = torch.ones_like(param)

    class InvalidScaler:
        def get_scale(self):
            return scale

        def unscale_(self, optimizer):
            pytest.fail("unscale must not run with an invalid scale")

    trainer = object.__new__(BaseTrainer)
    trainer.model, trainer.optimizer = model, optimizer
    trainer.scaler, trainer.ema, trainer.epoch = InvalidScaler(), None, 0
    before = param.detach().clone()
    with pytest.raises(RuntimeError, match="finite and positive"):
        trainer.optimizer_step()
    assert optimizer.state == {}
    assert torch.equal(param, before)


def test_invalid_checkpoint_state_is_rejected_before_loading():
    """Reject corrupted scaler/optimizer state before mutating live training state."""
    calls = []

    class FakeOptimizer:
        def load_state_dict(self, state):
            calls.append("optimizer")

    class FakeScaler:
        def load_state_dict(self, state):
            calls.append("scaler")

    trainer = object.__new__(BaseTrainer)
    trainer.optimizer, trainer.scaler, trainer.ema = FakeOptimizer(), FakeScaler(), None
    checkpoint = {"optimizer": {"state": {0: {"exp_avg": torch.tensor([float("nan")])}}}, "scaler": {"scale": 0.0}}

    with pytest.raises(RuntimeError, match="checkpoint optimizer"):
        trainer._load_checkpoint_state(checkpoint)
    assert calls == []


@pytest.mark.parametrize("poison_state", [False, True])
def test_optimizer_step_does_not_propagate_post_step_corruption_to_ema(poison_state):
    """Stop after corrupted parameters or optimizer state before the EMA receives the bad update."""
    model = torch.nn.Linear(2, 1, bias=False)

    class CorruptingOptimizer(torch.optim.SGD):
        def step(self, closure=None):
            super().step(closure)
            param = self.param_groups[0]["params"][0]
            if poison_state:
                self.state[param]["momentum_buffer"] = torch.full_like(param, float("nan"))
            else:
                with torch.no_grad():
                    param.fill_(float("nan"))

    optimizer = CorruptingOptimizer(model.parameters(), lr=0.1, momentum=0.9)
    next(model.parameters()).grad = torch.ones_like(next(model.parameters()))

    class FakeScaler:
        def get_scale(self):
            return 1.0

        def unscale_(self, optimizer):
            pass

        def step(self, optimizer):
            optimizer.step()

        def update(self):
            pass

    class FakeEMA:
        updates = 0

        def update(self, model):
            self.updates += 1

    trainer = object.__new__(BaseTrainer)
    trainer.model, trainer.optimizer = model, optimizer
    trainer.scaler, trainer.ema, trainer.epoch = FakeScaler(), FakeEMA(), 0
    expected = "post-step optimizer" if poison_state else "post-step live model"
    with pytest.raises(RuntimeError, match=expected):
        trainer.optimizer_step()
    assert trainer.ema.updates == 0


@pytest.mark.parametrize(
    "kwargs,uses_weights",
    [({}, True), ({"pretrained": True}, True), ({"pretrained": False}, False), ({"pretrained": MODEL}, True)],
)
@pytest.mark.skipif(IS_RASPBERRYPI, reason="Edge devices not intended for training")
def test_train_reuses_loaded_checkpoint_model(monkeypatch, kwargs, uses_weights):
    """Test training reuses loaded checkpoint config while respecting the pretrained argument."""
    model = YOLO("yolo26n.yaml")
    model.ckpt = {"checkpoint": True}
    model.ckpt_path = "/tmp/fake.pt"
    model.overrides["model"] = "ul://glenn-jocher/m2/exp-14"
    model.overrides["pretrained"] = False
    original_model = model.model
    captured = {}

    class FakeTrainer:
        def __init__(self, overrides=None, _callbacks=None):
            self.overrides = overrides
            self.callbacks = _callbacks
            self.model = None
            self.validator = SimpleNamespace(metrics=None)
            self.best = MODEL.parent / "nonexistent-best.pt"
            self.last = MODEL
            captured["trainer"] = self

        def get_model(self, cfg=None, weights=None, verbose=True):
            captured["cfg"] = cfg
            captured["weights"] = weights
            return original_model

        def train(self):
            return None

    monkeypatch.setattr("ultralytics.engine.model.checks.check_pip_update_available", lambda: None)
    monkeypatch.setattr(model, "_smart_load", lambda key: FakeTrainer)
    monkeypatch.setattr(
        "ultralytics.engine.model.load_checkpoint",
        lambda path: (original_model, {"checkpoint": True}),
    )

    model.train(data="coco8.yaml", epochs=1, **kwargs)

    assert captured["trainer"].model is original_model, "Trainer model does not match original"
    assert captured["cfg"] == original_model.yaml, f"Config mismatch: {captured['cfg']} != {original_model.yaml}"
    assert captured["weights"] is (original_model if uses_weights else None), "Unexpected weights loaded"


def test_train_multi_custom_trainer_metrics_and_failure_keys(monkeypatch, tmp_path):
    """Test custom multi-dataset runs keep memory metrics and unique failure keys."""
    model = YOLO(MODEL)
    calls = 0

    class FakeTrainer:
        def __init__(self, overrides=None, _callbacks=None):
            pass

        def get_model(self, cfg=None, weights=None, verbose=True):
            return model.model

        def train(self):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError("failed repeated dataset")
            self.validator = SimpleNamespace(metrics=SimpleNamespace(results_dict={"fitness": 1.0}))

    monkeypatch.setattr("ultralytics.engine.model.checks.check_pip_update_available", lambda: None)
    results = model.train(
        data=["coco8.yaml", "coco8.yaml"],
        project=tmp_path,
        plots=False,
        save=False,
        trainer=FakeTrainer,
    )

    assert model.trainer.trainer is FakeTrainer
    assert results == {"coco8": {"fitness": 1.0}, "coco8-2": None}


@pytest.mark.parametrize("pretrained,uses_weights", [(True, True), (False, False), (MODEL, True)])
def test_setup_model_respects_pretrained_arg_for_pt_models(monkeypatch, pretrained, uses_weights):
    """Test .pt models use checkpoint config while respecting the pretrained argument."""
    captured = {}
    checkpoint_model = SimpleNamespace(yaml={"nc": 80})
    trainer = object.__new__(BaseTrainer)
    trainer.model = "yolo26n.pt"
    trainer.args = SimpleNamespace(pretrained=pretrained)
    trainer.resume = False

    def fake_get_model(cfg=None, weights=None, verbose=True):
        captured["cfg"] = cfg
        captured["weights"] = weights
        return SimpleNamespace()

    trainer.get_model = fake_get_model
    monkeypatch.setattr(
        "ultralytics.engine.trainer.load_checkpoint", lambda path: (checkpoint_model, {"checkpoint": True})
    )

    trainer.setup_model()

    assert captured["cfg"] == checkpoint_model.yaml, "Checkpoint config was not used"
    assert captured["weights"] is (checkpoint_model if uses_weights else None), "Unexpected weights loaded"
