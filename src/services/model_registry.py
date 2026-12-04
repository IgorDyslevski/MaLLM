import json
import logging
import tempfile
from importlib.metadata import version as package_version
from pathlib import Path
from uuid import uuid4

import mlflow.pyfunc
import pandas as pd
import torch
from mlflow.artifacts import download_artifacts
from mlflow.exceptions import MlflowException
from mlflow.models import ModelSignature
from mlflow.pyfunc import PyFuncModel, PythonModelContext
from mlflow.tracking import MlflowClient
from mlflow.types import ColSpec, Schema

from src.schemas import (
    AliasCheck,
    ExperimentResult,
    ExperimentRunResult,
    GenerationRequest,
    GenerationResult,
    RegisteredVersion,
    RegistryConfig,
    RegistryResult,
    TokenizerConfig,
    TrainingPoint,
    TransformerConfig,
)
from src.services.inference import process
from src.services.language_model import TransformerLanguageModel
from src.services.registered_model import RegisteredLanguageModel

logger = logging.getLogger(__name__)


def package_model(
    client: MlflowClient,
    source: ExperimentRunResult,
    destination: Path,
    example: GenerationRequest,
) -> None:
    """Упаковать веса и исходный код в MLflow Model и проверить предсказание."""
    run = client.get_run(source.run_id)
    if run.info.status != "FINISHED":
        raise ValueError("Для регистрации нужен успешно завершённый Run")
    artifacts: dict[str, str] = {}
    for name, filename in (
        ("weights", "weights.pt"),
        ("config", "config.json"),
        ("tokenizer", "tokenizer.json"),
    ):
        artifacts[name] = client.download_artifacts(
            source.run_id, f"model/{filename}", str(destination.parent)
        )
    reference = RegisteredLanguageModel()
    reference.load_context(PythonModelContext(artifacts=artifacts, model_config=None))
    inputs = pd.DataFrame([example.model_dump()])
    expected = reference.predict(inputs)
    root = Path(__file__).resolve().parents[1]
    requirements = [
        "--extra-index-url https://download.pytorch.org/whl/cpu",
        *[
            f"{name}=={package_version(name)}"
            for name in ("torch", "mlflow", "pandas", "pydantic")
        ],
    ]
    signature = ModelSignature(
        inputs=Schema(
            [
                ColSpec("string", "prompt"),
                ColSpec("long", "max_new_tokens", required=False),
                ColSpec("long", "seed", required=False),
            ]
        ),
        outputs=Schema([ColSpec("string", "text")]),
    )
    mlflow.pyfunc.save_model(
        path=str(destination),
        python_model=str(root / "model_definition.py"),
        code_paths=[str(root)],
        artifacts=artifacts,
        signature=signature,
        input_example=inputs,
        pip_requirements=requirements,
    )
    restored = mlflow.pyfunc.load_model(str(destination))
    if not restored.predict(inputs).equals(expected):
        raise RuntimeError("MLflow Model не воспроизводит предсказание исходной модели")


def register_version(
    client: MlflowClient,
    config: RegistryConfig,
    source: ExperimentRunResult,
    registration_id: str,
) -> RegisteredVersion:
    """Создать версию из отдельного неизменяемого пакета исходного Run."""
    artifact_path = f"registry_models/{registration_id}"
    with tempfile.TemporaryDirectory() as directory:
        destination = Path(directory) / "mlflow_model"
        package_model(client, source, destination, config.example)
        client.log_artifacts(source.run_id, str(destination), artifact_path)
    registered = client.create_model_version(
        config.name,
        source=f"runs:/{source.run_id}/{artifact_path}",
        run_id=source.run_id,
        await_creation_for=30,
        tags={
            "variant": source.name,
            "val_loss": str(source.metrics.val_loss),
            "verification": "passed",
        },
        description=(
            f"{source.name}; validation loss={source.metrics.val_loss:.4f}; "
            f"source run={source.run_id}"
        ),
    )
    if registered.status != "READY":
        raise RuntimeError("Версия модели не готова к использованию")
    return RegisteredVersion(
        version=str(registered.version),
        run_id=source.run_id,
        variant=source.name,
        model_uri=f"models:/{config.name}/{registered.version}",
    )


def parse_model_ref(model_uri: str) -> tuple[str, str, str | None]:
    """Разобрать URI models:/name@alias или models:/name/version."""
    if not model_uri.startswith("models:/"):
        raise ValueError("Ожидается URI models:/name/version или models:/name@alias")
    selection = model_uri.removeprefix("models:/")
    if "@" in selection:
        name, alias = selection.split("@", 1)
        return name, alias, None
    name, version = selection.split("/", 1)
    return name, "direct", version


def resolve_model_metadata(client: MlflowClient, model_uri: str) -> tuple[str, str]:
    """Вернуть пару (alias, version) зарегистрированной модели для телеметрии."""
    name, alias, version = parse_model_ref(model_uri)
    if version is not None:
        return alias, version
    try:
        resolved = client.get_model_version_by_alias(name, alias)
    except (MlflowException, AttributeError, RuntimeError):
        return alias, "unknown"
    raw_version = getattr(resolved, "version", None)
    return alias, str(raw_version) if isinstance(raw_version, str | int) else "unknown"


def _seed_experiment_runs(
    client: MlflowClient, model_name: str, directory: Path
) -> ExperimentResult:
    experiment = client.get_experiment_by_name(f"{model_name}-bootstrap")
    experiment_id = (
        experiment.experiment_id
        if experiment is not None
        else client.create_experiment(f"{model_name}-bootstrap")
    )
    chars = sorted(set("0123456789+-*/=? Whatis\n"))
    runs: list[ExperimentRunResult] = []
    torch.manual_seed(42)
    for variant, layers in (("baseline", 2), ("compact-2-layers", 1)):
        run = client.create_run(experiment_id)
        variant_dir = directory / variant
        variant_dir.mkdir(parents=True, exist_ok=True)
        config = TransformerConfig(block_size=32, n_embd=16, n_head=2, n_layer=layers)
        model = TransformerLanguageModel(config, len(chars))
        torch.save(model.state_dict(), variant_dir / "weights.pt")
        (variant_dir / "config.json").write_text(
            config.model_dump_json(), encoding="utf-8"
        )
        (variant_dir / "tokenizer.json").write_text(
            TokenizerConfig(chars=chars).model_dump_json(), encoding="utf-8"
        )
        client.log_artifacts(run.info.run_id, str(variant_dir), "model")
        client.set_terminated(run.info.run_id)
        runs.append(
            ExperimentRunResult(
                name=variant,
                run_id=run.info.run_id,
                artifact_uri=run.info.artifact_uri,
                parameter_count=sum(p.numel() for p in model.parameters()),
                training_seconds=0.0,
                metrics=TrainingPoint(
                    step=1,
                    train_loss=1.0,
                    val_loss=1.0,
                    val_accuracy=0.5,
                    val_perplexity=3.0,
                    val_tokens=16,
                ),
            )
        )
    return ExperimentResult(
        experiment_id=experiment_id,
        suite_id="bootstrap",
        training_rows=10,
        validation_rows=2,
        runs=runs,
    )


def ensure_default_models(client: MlflowClient, model_name: str = "MaLLM") -> None:
    """Создать начальные версии MaLLM и alias champion, если реестр пуст."""
    try:
        client.get_model_version_by_alias(model_name, "champion")
    except MlflowException:
        with tempfile.TemporaryDirectory() as directory:
            experiments = _seed_experiment_runs(client, model_name, Path(directory))
            config = RegistryConfig(
                name=model_name,
                results_file=Path(directory) / "results.json",
            )
            register_models(config, experiments, client, uuid4().hex)
        return
    logger.info(
        "Registered model alias already exists",
        extra={"fields": {"event": "model_bootstrap_skipped", "model": model_name}},
    )


def load_registered_model(client: MlflowClient, model_uri: str) -> PyFuncModel:
    """Загрузить модель по версии или alias через заданный MLflow-клиент."""
    if not model_uri.startswith("models:/"):
        raise ValueError("Ожидается URI models:/name/version или models:/name@alias")
    logger.info(
        "Loading registered model",
        extra={"fields": {"event": "model_loading", "model_uri": model_uri}},
    )
    selection = model_uri.removeprefix("models:/")
    if "@" in selection:
        name, alias = selection.split("@", 1)
        version = str(client.get_model_version_by_alias(name, alias).version)
    else:
        name, version = selection.split("/", 1)
    source = client.get_model_version_download_uri(name, version)
    with tempfile.TemporaryDirectory() as directory:
        local = download_artifacts(
            artifact_uri=source,
            dst_path=directory,
            tracking_uri=client.tracking_uri,
            registry_uri=client.tracking_uri,
        )
        model = mlflow.pyfunc.load_model(local)
    logger.info(
        "Registered model loaded",
        extra={
            "fields": {
                "event": "model_loaded",
                "model_uri": model_uri,
                "model_version": version,
            }
        },
    )
    return model


def predict_registered_model(
    client: MlflowClient, model_uri: str, request: GenerationRequest
) -> GenerationResult:
    """Загрузить модель по версии или alias и продолжить текст."""
    return process(request, load_registered_model(client, model_uri))


def verify_alias(
    client: MlflowClient,
    config: RegistryConfig,
    alias: str,
    expected: RegisteredVersion,
) -> AliasCheck:
    """Проверить разрешение alias и совпадение с неизменяемой версией."""
    resolved = client.get_model_version_by_alias(config.name, alias)
    if str(resolved.version) != expected.version or resolved.run_id != expected.run_id:
        raise RuntimeError("Alias указывает на другую версию модели")
    uri = f"models:/{config.name}@{alias}"
    prediction = predict_registered_model(client, uri, config.example)
    reference = predict_registered_model(client, expected.model_uri, config.example)
    if prediction != reference:
        raise RuntimeError("Предсказание через alias не совпадает с выбранной версией")
    return AliasCheck(
        alias=alias, version=expected.version, model_uri=uri, prediction=prediction.text
    )


def register_models(
    config: RegistryConfig,
    experiments: ExperimentResult,
    client: MlflowClient,
    registration_id: str,
) -> RegistryResult:
    """Зарегистрировать версии и продемонстрировать переключение и откат alias."""
    runs = {run.name: run for run in experiments.runs}
    if config.champion_run not in runs or config.candidate_run not in runs:
        raise ValueError("В результатах эксперимента отсутствуют выбранные Runs")
    existing = client.search_registered_models(
        filter_string=f"name = '{config.name}'", max_results=1
    )
    if not existing:
        client.create_registered_model(
            config.name,
            description=(
                "Символьный Transformer для математических текстов; "
                "версии связаны с обучающими Runs."
            ),
        )
    champion = register_version(
        client, config, runs[config.champion_run], registration_id
    )
    candidate = register_version(
        client, config, runs[config.candidate_run], registration_id
    )
    client.set_registered_model_alias(config.name, "champion", champion.version)
    client.set_registered_model_alias(config.name, "candidate", candidate.version)
    checks = [
        verify_alias(client, config, "champion", champion),
        verify_alias(client, config, "candidate", candidate),
    ]
    for selected in (champion, candidate, champion):
        client.set_registered_model_alias(
            config.name, config.demo_alias, selected.version
        )
        checks.append(verify_alias(client, config, config.demo_alias, selected))
    result = RegistryResult(
        name=config.name, champion=champion, candidate=candidate, checks=checks
    )
    report = {
        "registration_id": registration_id,
        **result.model_dump(),
    }
    for selected in (champion, candidate):
        client.log_text(
            selected.run_id,
            json.dumps(report, ensure_ascii=False, indent=2),
            f"registry/{registration_id}/report.json",
        )
    return result
