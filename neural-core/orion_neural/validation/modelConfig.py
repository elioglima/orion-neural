from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional


@dataclass(frozen=True)
class SpecialTokens:
    pad_id: int
    unk_id: int
    bos_id: int
    eos_id: int
    reserved_count: int
    first_user_token_id: int


@dataclass(frozen=True)
class PathsConfig:
    datasets_pending: str
    datasets_approved: str
    datasets_rejected: str
    datasets_trained: str
    vocab_dir: str
    configs_dir: str
    models_active: str
    models_staging: str
    models_archive: str
    models_training: str


@dataclass(frozen=True)
class DatasetLoaderPolicy:
    assume_approved_when_missing: bool
    skip_when_approved_false: bool


@dataclass(frozen=True)
class TrainingSplitConfig:
    train_ratio: float
    seed: int


@dataclass(frozen=True)
class TrainingHyperparams:
    epochs: int
    batch_size: int
    learning_rate: float
    weight_decay: float
    grad_clip_norm: float
    log_interval_steps: int
    inference_max_new_tokens: int


@dataclass(frozen=True)
class VocabPersistence:
    file_name: str
    relative_to: str


@dataclass(frozen=True)
class ModelConfigV1:
    model_version: str
    embedding_dim: int
    vocab_size: int
    max_positions: int
    attention_dim: int
    ffn_hidden_dim: int
    projection_vocab_dim: int
    special_tokens: SpecialTokens
    vocab_persistence: VocabPersistence
    paths: PathsConfig
    dataset_loader: DatasetLoaderPolicy
    training_split: TrainingSplitConfig
    training_hyperparams: TrainingHyperparams


def _req_int(data: Mapping[str, Any], key: str) -> int:
    if key not in data:
        raise KeyError(key)
    value = data[key]
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"{key} must be int")
    return value


def _req_str(data: Mapping[str, Any], key: str) -> str:
    if key not in data:
        raise KeyError(key)
    value = data[key]
    if not isinstance(value, str):
        raise ValueError(f"{key} must be str")
    return value


def _req_float(data: Mapping[str, Any], key: str) -> float:
    if key not in data:
        raise KeyError(key)
    value = data[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{key} must be float")
    return float(value)


def _req_bool(data: Mapping[str, Any], key: str) -> bool:
    if key not in data:
        raise KeyError(key)
    value = data[key]
    if not isinstance(value, bool):
        raise ValueError(f"{key} must be bool")
    return value


def _opt_int(data: Mapping[str, Any], key: str, default: int) -> int:
    if key not in data:
        return default
    value = data[key]
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"{key} must be int")
    return value


def _opt_float(data: Mapping[str, Any], key: str, default: float) -> float:
    if key not in data:
        return default
    value = data[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{key} must be float")
    return float(value)


def _parse_training_hyperparams(raw: Any) -> TrainingHyperparams:
    data: Mapping[str, Any] = raw if isinstance(raw, dict) else {}
    return TrainingHyperparams(
        epochs=_opt_int(data, "epochs", 50),
        batch_size=_opt_int(data, "batchSize", 4),
        learning_rate=_opt_float(data, "learningRate", 0.001),
        weight_decay=_opt_float(data, "weightDecay", 0.0),
        grad_clip_norm=_opt_float(data, "gradClipNorm", 1.0),
        log_interval_steps=_opt_int(data, "logIntervalSteps", 5),
        inference_max_new_tokens=_opt_int(data, "inferenceMaxNewTokens", 64),
    )


def modelConfigV1FromDict(data: Mapping[str, Any]) -> ModelConfigV1:
    st = data["specialTokens"]
    paths = data["paths"]
    dl = data["datasetLoader"]
    ts = data["trainingSplit"]
    vp = data["vocabPersistence"]

    special = SpecialTokens(
        pad_id=_req_int(st, "padId"),
        unk_id=_req_int(st, "unkId"),
        bos_id=_req_int(st, "bosId"),
        eos_id=_req_int(st, "eosId"),
        reserved_count=_req_int(st, "reservedCount"),
        first_user_token_id=_req_int(st, "firstUserTokenId"),
    )

    paths_cfg = PathsConfig(
        datasets_pending=_req_str(paths, "datasetsPending"),
        datasets_approved=_req_str(paths, "datasetsApproved"),
        datasets_rejected=_req_str(paths, "datasetsRejected"),
        datasets_trained=_req_str(paths, "datasetsTrained"),
        vocab_dir=_req_str(paths, "vocabDir"),
        configs_dir=_req_str(paths, "configsDir"),
        models_active=_req_str(paths, "modelsActive"),
        models_staging=_req_str(paths, "modelsStaging"),
        models_archive=_req_str(paths, "modelsArchive"),
        models_training=_req_str(paths, "modelsTraining"),
    )

    dataset_loader = DatasetLoaderPolicy(
        assume_approved_when_missing=_req_bool(dl, "assumeApprovedWhenMissing"),
        skip_when_approved_false=_req_bool(dl, "skipWhenApprovedFalse"),
    )

    training_split = TrainingSplitConfig(
        train_ratio=_req_float(ts, "trainRatio"),
        seed=_req_int(ts, "seed"),
    )

    vocab_persistence = VocabPersistence(
        file_name=_req_str(vp, "fileName"),
        relative_to=_req_str(vp, "relativeTo"),
    )

    training_hyperparams = _parse_training_hyperparams(data.get("trainingHyperparams"))

    return ModelConfigV1(
        model_version=_req_str(data, "modelVersion"),
        embedding_dim=_req_int(data, "embeddingDim"),
        vocab_size=_req_int(data, "vocabSize"),
        max_positions=_req_int(data, "maxPositions"),
        attention_dim=_req_int(data, "attentionDim"),
        ffn_hidden_dim=_req_int(data, "ffnHiddenDim"),
        projection_vocab_dim=_req_int(data, "projectionVocabDim"),
        special_tokens=special,
        vocab_persistence=vocab_persistence,
        paths=paths_cfg,
        dataset_loader=dataset_loader,
        training_split=training_split,
        training_hyperparams=training_hyperparams,
    )


def loadModelConfig(path: Path) -> ModelConfigV1:
    text = path.read_text(encoding="utf-8")
    data: Dict[str, Any] = json.loads(text)
    return modelConfigV1FromDict(data)


def defaultModelConfigPath(repo_root: Path) -> Path:
    return repo_root / "storage" / "configs" / "modelConfigV1.json"
