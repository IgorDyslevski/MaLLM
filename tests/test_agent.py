import asyncio
import json
import logging
from unittest.mock import AsyncMock

import aiohttp
import pytest
from fastapi.testclient import TestClient
from psycopg import OperationalError
from pydantic import ValidationError

from src.app import create_app
from src.config import AgentSettings, DatabaseSettings
from src.exceptions import AgentExecutionError, AgentUnavailableError
from src.logs import setup_logging
from src.schemas import (
    AgentChatResponse,
    AgentToolTrace,
    SimilarTaskMatch,
    StoredTaskResult,
    TrainingFeedbackInput,
    TrainingFeedbackList,
    TrainingFeedbackRecord,
)
from src.services.agent import (
    LlmChoice,
    LlmCompletionResponse,
    LlmMessage,
    LlmToolCall,
    LlmToolFunction,
    handle_task_dislike,
    request_completion,
    run_agent,
)
from src.services.agent_tools import evaluate_math, execute_tool
from src.services.rag import (
    find_similar_tasks,
    index_missing_tasks,
    request_embeddings,
)
from src.services.task_store import (
    format_vector,
    get_task_result,
    list_training_samples,
    list_unembedded_tasks,
    save_task_embeddings,
    save_training_sample,
    search_task_embeddings,
)


def test_evaluate_math_computes_exact_answer_and_rejects_unsafe_input() -> None:
    assert evaluate_math("3 * (7 - 2)") == "15"
    assert evaluate_math("2^4") == "16"
    with pytest.raises(ValueError, match="Допустимы"):
        evaluate_math("__import__('os').system('id')")
    with pytest.raises(ValueError, match="конечного значения"):
        evaluate_math("1 / 0")
    with pytest.raises(ValueError, match="Не удалось"):
        evaluate_math("(1 +")


def test_training_feedback_rejects_essays_and_multiline_answers() -> None:
    valid = TrainingFeedbackInput(
        task_id="t-1",
        prompt="What is 3 * 7?",
        model_response="What is 3 * 7?\n99",
        corrected_response=" 21 ",
    )
    assert valid.corrected_response == "21"
    with pytest.raises(ValidationError, match="одной короткой строкой"):
        TrainingFeedbackInput(
            task_id="t-1",
            prompt="What is 3 * 7?",
            model_response="99",
            corrected_response="Ответ:\n21",
        )
    with pytest.raises(ValidationError, match="одной короткой строкой"):
        TrainingFeedbackInput(
            task_id="t-1",
            prompt="What is 3 * 7?",
            model_response="99",
            corrected_response="```21```",
        )


def test_execute_tool_handles_all_tools_and_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    database = DatabaseSettings(username="u", password="p")
    agent = AgentSettings(api_key="test-key")
    stored = StoredTaskResult(
        task_id="t-1",
        prompt="What is 2 + 2?",
        text="What is 2 + 2?\n5",
        processing_seconds=0.2,
        completed_at="2026-12-04T12:00:00Z",
    )
    record = TrainingFeedbackRecord(
        task_id="t-1",
        prompt="What is 2 + 2?",
        model_response="What is 2 + 2?\n5",
        corrected_response="4",
        text="What is 2 + 2?\n4",
        comment="wrong",
        created_at="2026-12-04T12:01:00Z",
    )
    monkeypatch.setattr(
        "src.services.agent_tools.get_task_result",
        AsyncMock(side_effect=[stored, None]),
    )
    monkeypatch.setattr(
        "src.services.agent_tools.save_training_sample",
        AsyncMock(return_value=record),
    )
    monkeypatch.setattr(
        "src.services.agent_tools.list_training_samples",
        AsyncMock(return_value=TrainingFeedbackList(total=1, samples=[record])),
    )

    _, out_task = asyncio.run(
        execute_tool("get_task_result", '{"task_id": "t-1"}', database, agent)
    )
    assert json.loads(out_task)["task_id"] == "t-1"

    _, out_missing = asyncio.run(
        execute_tool("get_task_result", '{"task_id": "missing"}', database, agent)
    )
    assert "не найдена" in json.loads(out_missing)["error"]

    _, out_math = asyncio.run(
        execute_tool("evaluate_math", '{"expression": "2 + 2"}', database, agent)
    )
    assert json.loads(out_math)["result"] == "4"

    _, out_save = asyncio.run(
        execute_tool(
            "save_training_sample",
            json.dumps(
                {
                    "task_id": "t-1",
                    "prompt": "What is 2 + 2?",
                    "model_response": "5",
                    "corrected_response": "4",
                }
            ),
            database,
            agent,
        )
    )
    assert json.loads(out_save)["corrected_response"] == "4"

    _, out_list = asyncio.run(
        execute_tool("list_training_samples", '{"limit": 5}', database, agent)
    )
    assert json.loads(out_list)["total"] == 1

    _, out_unknown = asyncio.run(execute_tool("unknown_tool", "{}", database, agent))
    assert "Неизвестный инструмент" in json.loads(out_unknown)["error"]

    _, out_bad_json = asyncio.run(
        execute_tool("evaluate_math", "{bad", database, agent)
    )
    assert "JSON" in json.loads(out_bad_json)["error"]


def test_agent_dislike_runs_tools_and_saves_short_sample(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    database = DatabaseSettings(username="u", password="p")
    settings = AgentSettings(api_key="sk-test", max_steps=4, _env_file=None)
    stored = StoredTaskResult(
        task_id="t-42",
        prompt="What is 3 * 7?",
        text="What is 3 * 7?\n19",
        processing_seconds=0.2,
        completed_at="2026-12-04T12:00:00Z",
    )
    saved = TrainingFeedbackRecord(
        task_id="t-42",
        prompt="What is 3 * 7?",
        model_response="What is 3 * 7?\n19",
        corrected_response="21",
        text="What is 3 * 7?\n21",
        comment="ошибка",
        created_at="2026-12-04T12:01:00Z",
    )
    monkeypatch.setattr(
        "src.services.agent_tools.get_task_result", AsyncMock(return_value=stored)
    )
    save_mock = AsyncMock(return_value=saved)
    monkeypatch.setattr("src.services.agent_tools.save_training_sample", save_mock)

    turns = [
        LlmCompletionResponse(
            choices=[
                LlmChoice(
                    message=LlmMessage(
                        tool_calls=[
                            LlmToolCall(
                                id="c1",
                                function=LlmToolFunction(
                                    name="get_task_result",
                                    arguments='{"task_id": "t-42"}',
                                ),
                            )
                        ]
                    )
                )
            ]
        ),
        LlmCompletionResponse(
            choices=[
                LlmChoice(
                    message=LlmMessage(
                        tool_calls=[
                            LlmToolCall(
                                id="c2",
                                function=LlmToolFunction(
                                    name="evaluate_math",
                                    arguments='{"expression": "3 * 7"}',
                                ),
                            ),
                            LlmToolCall(
                                id="c3",
                                function=LlmToolFunction(
                                    name="save_training_sample",
                                    arguments=json.dumps(
                                        {
                                            "task_id": "t-42",
                                            "prompt": "What is 3 * 7?",
                                            "model_response": "What is 3 * 7?\n19",
                                            "corrected_response": "21",
                                            "comment": "ошибка",
                                        }
                                    ),
                                ),
                            ),
                        ]
                    )
                )
            ]
        ),
        LlmCompletionResponse(
            choices=[
                LlmChoice(
                    message=LlmMessage(
                        content="Правильный ответ: 21. Пример сохранён в выборку."
                    )
                )
            ]
        ),
    ]
    caller = AsyncMock(side_effect=turns)
    result = asyncio.run(
        handle_task_dislike("t-42", "ошибка", settings, database, caller)
    )
    assert result.reply == "Правильный ответ: 21. Пример сохранён в выборку."
    assert [t.name for t in result.tool_calls] == [
        "get_task_result",
        "evaluate_math",
        "save_training_sample",
    ]
    save_mock.assert_awaited_once()


def test_run_agent_raises_on_max_steps_and_empty_reply() -> None:
    database = DatabaseSettings(username="u", password="p")
    settings = AgentSettings(api_key="sk-test", max_steps=1, _env_file=None)
    loop_caller = AsyncMock(
        return_value=LlmCompletionResponse(
            choices=[
                LlmChoice(
                    message=LlmMessage(
                        tool_calls=[
                            LlmToolCall(
                                id="c1",
                                function=LlmToolFunction(
                                    name="evaluate_math",
                                    arguments='{"expression": "1 + 1"}',
                                ),
                            )
                        ]
                    )
                )
            ]
        )
    )
    with pytest.raises(AgentExecutionError, match="лимит шагов"):
        asyncio.run(run_agent("hi", settings, database, loop_caller))

    empty_caller = AsyncMock(
        return_value=LlmCompletionResponse(
            choices=[LlmChoice(message=LlmMessage(content="   "))]
        )
    )
    with pytest.raises(AgentExecutionError, match="пустой ответ"):
        asyncio.run(run_agent("hi", settings, database, empty_caller))


def test_request_completion_handles_auth_http_and_schema_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(AgentUnavailableError, match="AGENT_API_KEY"):
        asyncio.run(
            request_completion([], [], AgentSettings(api_key="", _env_file=None))
        )

    settings = AgentSettings(api_key="sk-test", _env_file=None)
    monkeypatch.setattr(
        "src.services.agent._post_completion",
        AsyncMock(side_effect=aiohttp.ClientError("down")),
    )
    with pytest.raises(AgentUnavailableError, match="недоступен"):
        asyncio.run(request_completion([], [], settings))

    monkeypatch.setattr(
        "src.services.agent._post_completion",
        AsyncMock(return_value=(503, "unavailable")),
    )
    with pytest.raises(AgentUnavailableError, match="503"):
        asyncio.run(request_completion([], [], settings))

    monkeypatch.setattr(
        "src.services.agent._post_completion",
        AsyncMock(return_value=(400, "bad request")),
    )
    with pytest.raises(AgentExecutionError, match="400"):
        asyncio.run(request_completion([], [], settings))

    monkeypatch.setattr(
        "src.services.agent._post_completion",
        AsyncMock(return_value=(200, "not-json")),
    )
    with pytest.raises(AgentExecutionError, match="Некорректный формат"):
        asyncio.run(request_completion([], [], settings))

    valid_body = json.dumps(
        {"choices": [{"message": {"role": "assistant", "content": "21"}}]}
    )
    monkeypatch.setattr(
        "src.services.agent._post_completion",
        AsyncMock(return_value=(200, valid_body)),
    )
    parsed = asyncio.run(request_completion([], [], settings))
    assert parsed.choices[0].message.content == "21"


def test_api_task_get_dislike_and_agent_chat_endpoints(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stored = StoredTaskResult(
        task_id="t-1",
        prompt="2+2?",
        text="5",
        processing_seconds=0.2,
        completed_at="2026-12-04T12:00:00Z",
    )
    monkeypatch.setattr(
        "src.api.process.get_task_result",
        AsyncMock(side_effect=[stored, None, OperationalError("db down")]),
    )
    with TestClient(create_app()) as client:
        ok = client.get("/api/v1/tasks/t-1")
        assert ok.status_code == 200
        assert ok.json()["prompt"] == "2+2?"
        assert client.get("/api/v1/tasks/missing").status_code == 404
        assert client.get("/api/v1/tasks/err").status_code == 503

    reply = AgentChatResponse(
        reply="Ответ: 4.",
        tool_calls=[AgentToolTrace(name="evaluate_math", arguments={}, output="4")],
    )
    monkeypatch.setattr(
        "src.api.agent.handle_task_dislike",
        AsyncMock(
            side_effect=[
                reply,
                AgentUnavailableError("no key"),
                AgentExecutionError("bad"),
            ]
        ),
    )
    monkeypatch.setattr(
        "src.api.agent.run_agent",
        AsyncMock(
            side_effect=[
                reply,
                AgentUnavailableError("no key"),
                AgentExecutionError("bad"),
            ]
        ),
    )
    with TestClient(create_app()) as client:
        assert (
            client.post(
                "/api/v1/tasks/t-1/dislike", json={"comment": "err"}
            ).status_code
            == 200
        )
        assert client.post("/api/v1/tasks/t-1/dislike", json={}).status_code == 503
        assert client.post("/api/v1/tasks/t-1/dislike", json={}).status_code == 502

        assert (
            client.post("/api/v1/agent/chat", json={"message": "Статус?"}).status_code
            == 200
        )
        assert (
            client.post("/api/v1/agent/chat", json={"message": "Статус?"}).status_code
            == 503
        )
        assert (
            client.post("/api/v1/agent/chat", json={"message": "Статус?"}).status_code
            == 502
        )


def test_task_store_feedback_and_api_key_redaction(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cursor = AsyncMock()
    cursor.fetchone.side_effect = [
        ("t-1", "2+2?", "5", 0.2, "2026-12-04T12:00:00Z"),
        ("t-1", "2+2?", "5", "4", "2+2?\n4", "fix", "2026-12-04T12:01:00Z"),
        (1,),
    ]
    cursor.fetchall.return_value = [
        ("t-1", "2+2?", "5", "4", "2+2?\n4", "fix", "2026-12-04T12:01:00Z")
    ]
    conn = AsyncMock()
    conn.__aenter__.return_value = conn
    conn.execute.return_value = cursor
    monkeypatch.setattr("src.services.task_store.connect", AsyncMock(return_value=conn))
    database = DatabaseSettings(username="u", password="p")

    fetched = asyncio.run(get_task_result(database, "t-1"))
    assert fetched is not None and fetched.text == "5"
    saved = asyncio.run(
        save_training_sample(
            database,
            TrainingFeedbackInput(
                task_id="t-1",
                prompt="2+2?",
                model_response="5",
                corrected_response="4",
                comment="fix",
            ),
        )
    )
    assert saved.text == "2+2?\n4"
    listed = asyncio.run(list_training_samples(database, 10))
    assert listed.total == 1 and len(listed.samples) == 1

    monkeypatch.setenv("AGENT_API_KEY", "sk-secret-key-999")
    setup_logging("INFO", "api")
    logging.getLogger("test").info("leaked sk-secret-key-999")
    output = capsys.readouterr().out
    assert "sk-secret-key-999" not in output
    assert "[REDACTED]" in output


def test_request_embeddings_handles_order_and_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    empty_key = AgentSettings(api_key="", embedding_model="embed-1")
    assert asyncio.run(request_embeddings([], empty_key)) == []
    with pytest.raises(AgentUnavailableError, match="AGENT_API_KEY"):
        asyncio.run(request_embeddings(["1 + 1"], empty_key))

    settings = AgentSettings(api_key="secret", embedding_model="embed-1")
    monkeypatch.setattr(
        "src.services.rag._post_embeddings",
        AsyncMock(side_effect=aiohttp.ClientError("network down")),
    )
    with pytest.raises(AgentUnavailableError, match="недоступен"):
        asyncio.run(request_embeddings(["1 + 1"], settings))

    for status in (401, 403, 502):
        monkeypatch.setattr(
            "src.services.rag._post_embeddings",
            AsyncMock(return_value=(status, "err")),
        )
        with pytest.raises(AgentUnavailableError, match=str(status)):
            asyncio.run(request_embeddings(["1 + 1"], settings))

    monkeypatch.setattr(
        "src.services.rag._post_embeddings",
        AsyncMock(return_value=(400, "bad request")),
    )
    with pytest.raises(AgentExecutionError, match="400"):
        asyncio.run(request_embeddings(["1 + 1"], settings))

    monkeypatch.setattr(
        "src.services.rag._post_embeddings",
        AsyncMock(return_value=(200, "{broken")),
    )
    with pytest.raises(AgentExecutionError, match="Некорректный формат"):
        asyncio.run(request_embeddings(["1 + 1"], settings))

    mismatch_body = json.dumps({"data": [{"index": 0, "embedding": [1.0, 0.0]}]})
    monkeypatch.setattr(
        "src.services.rag._post_embeddings",
        AsyncMock(return_value=(200, mismatch_body)),
    )
    with pytest.raises(AgentExecutionError, match="не совпадает"):
        asyncio.run(request_embeddings(["a", "b"], settings))

    unordered_body = json.dumps(
        {
            "data": [
                {"index": 1, "embedding": [0.0, 1.0]},
                {"index": 0, "embedding": [1.0, 0.0]},
            ]
        }
    )
    monkeypatch.setattr(
        "src.services.rag._post_embeddings",
        AsyncMock(return_value=(200, unordered_body)),
    )
    assert asyncio.run(request_embeddings(["a", "b"], settings)) == [
        [1.0, 0.0],
        [0.0, 1.0],
    ]


def test_find_similar_tasks_indexes_and_handles_tool_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    database = DatabaseSettings(username="u", password="p")
    settings = AgentSettings(api_key="test-key", embedding_model="embed-1")
    pending = [
        StoredTaskResult(
            task_id="t-1",
            prompt="15 * 3",
            text="40",
            processing_seconds=0.1,
            completed_at="2026-12-04T12:00:00Z",
        )
    ]
    match = SimilarTaskMatch(
        task_id="t-1",
        prompt="15 * 3",
        model_response="40",
        corrected_response="45",
        score=0.95,
    )
    saved = AsyncMock()
    monkeypatch.setattr(
        "src.services.rag.list_unembedded_tasks",
        AsyncMock(side_effect=[pending, []]),
    )
    monkeypatch.setattr("src.services.rag.save_task_embeddings", saved)
    monkeypatch.setattr(
        "src.services.rag.search_task_embeddings",
        AsyncMock(return_value=[match]),
    )

    async def fake_embed(texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]

    assert asyncio.run(find_similar_tasks("", database, settings)).matches == []
    assert (
        asyncio.run(find_similar_tasks("15", database, settings, top_k=0)).matches == []
    )

    result = asyncio.run(
        find_similar_tasks(
            "15 * 4", database, settings, exclude_task_id="t-2", embed=fake_embed
        )
    )
    assert len(result.matches) == 1
    assert result.matches[0].task_id == "t-1"
    saved.assert_awaited_once_with(database, [("t-1", "15 * 3", [1.0, 0.0])], "embed-1")
    assert asyncio.run(index_missing_tasks(database, settings, fake_embed)) == 0

    monkeypatch.setattr(
        "src.services.rag.list_unembedded_tasks",
        AsyncMock(return_value=[]),
    )
    monkeypatch.setattr(
        "src.services.rag.request_embeddings",
        AsyncMock(return_value=[[1.0, 0.0]]),
    )
    _, raw = asyncio.run(
        execute_tool(
            "search_similar_tasks",
            json.dumps({"query": "15 * 3", "top_k": 2}),
            database,
            settings,
        )
    )
    assert json.loads(raw)["matches"][0]["corrected_response"] == "45"

    async def fail_embed(_texts: list[str]) -> list[list[float]]:
        raise AgentUnavailableError("provider down")

    with pytest.raises(AgentUnavailableError, match="provider down"):
        asyncio.run(find_similar_tasks("15 * 3", database, settings, embed=fail_embed))

    monkeypatch.setattr(
        "src.services.rag.list_unembedded_tasks",
        AsyncMock(return_value=pending),
    )
    with pytest.raises(AgentUnavailableError, match="provider down"):
        asyncio.run(find_similar_tasks("15 * 3", database, settings, embed=fail_embed))

    monkeypatch.setattr(
        "src.services.rag.list_unembedded_tasks",
        AsyncMock(side_effect=OperationalError("db down")),
    )
    _, err_raw = asyncio.run(
        execute_tool(
            "search_similar_tasks",
            json.dumps({"query": "15 * 3"}),
            database,
            settings,
        )
    )
    assert "db down" in json.loads(err_raw)["error"]


def test_task_store_pgvector_operations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert format_vector([1.0, 0.25, -0.5]) == "[1,0.25,-0.5]"
    cursor = AsyncMock()
    cursor.fetchall.return_value = [
        ("t-1", "15 * 3", "40", 0.15, "2026-12-04T12:00:00Z"),
    ]
    conn = AsyncMock()
    conn.__aenter__.return_value = conn
    conn.execute.return_value = cursor
    monkeypatch.setattr("src.services.task_store.connect", AsyncMock(return_value=conn))
    database = DatabaseSettings(username="u", password="p")

    rows = asyncio.run(list_unembedded_tasks(database, "embed-1", limit=10))
    assert len(rows) == 1
    assert rows[0].task_id == "t-1"

    asyncio.run(save_task_embeddings(database, [], "embed-1"))
    asyncio.run(
        save_task_embeddings(database, [("t-1", "15 * 3", [1.0, 0.0])], "embed-1")
    )

    assert (
        asyncio.run(search_task_embeddings(database, [1.0, 0.0], "embed-1", top_k=0))
        == []
    )
    cursor.fetchall.return_value = [
        ("t-1", "15 * 3", "40", "45", 0.91234),
        ("t-2", "15 * 4", "55", None, -0.1),
    ]
    matches = asyncio.run(
        search_task_embeddings(
            database, [1.0, 0.0], "embed-1", exclude_task_id="t-0", top_k=2
        )
    )
    assert [m.task_id for m in matches] == ["t-1", "t-2"]
    assert matches[0].score == 0.9123
    assert matches[0].corrected_response == "45"
    assert matches[1].score == 0.0
    assert matches[1].corrected_response is None


def test_dislike_proactively_fixes_similar_wrong_task(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tasks_by_id = {
        "t-1": StoredTaskResult(
            task_id="t-1",
            prompt="15 * 3",
            text="40",
            processing_seconds=0.1,
            completed_at="2026-12-04T12:00:00Z",
        ),
        "t-2": StoredTaskResult(
            task_id="t-2",
            prompt="15 * 4",
            text="55",
            processing_seconds=0.1,
            completed_at="2026-12-04T12:01:00Z",
        ),
    }
    saved_samples: list[TrainingFeedbackInput] = []

    async def fake_get(_db: DatabaseSettings, task_id: str) -> StoredTaskResult | None:
        return tasks_by_id.get(task_id)

    async def fake_save(
        _db: DatabaseSettings, sample: TrainingFeedbackInput
    ) -> TrainingFeedbackRecord:
        saved_samples.append(sample)
        return TrainingFeedbackRecord(
            task_id=sample.task_id,
            prompt=sample.prompt,
            model_response=sample.model_response,
            corrected_response=sample.corrected_response,
            text=f"{sample.prompt}\n{sample.corrected_response}",
            comment=sample.comment,
            created_at="2026-12-04T12:05:00Z",
        )

    monkeypatch.setattr("src.services.agent_tools.get_task_result", fake_get)
    monkeypatch.setattr("src.services.agent_tools.save_training_sample", fake_save)
    monkeypatch.setattr(
        "src.services.rag.index_missing_tasks",
        AsyncMock(return_value=0),
    )
    monkeypatch.setattr(
        "src.services.rag.request_embeddings",
        AsyncMock(return_value=[[1.0, 0.0]]),
    )
    monkeypatch.setattr(
        "src.services.rag.search_task_embeddings",
        AsyncMock(
            return_value=[
                SimilarTaskMatch(
                    task_id="t-2",
                    prompt="15 * 4",
                    model_response="55",
                    corrected_response=None,
                    score=0.92,
                )
            ]
        ),
    )

    step = 0

    async def fake_complete(
        _messages: list[dict[str, object]],
        _tools: list[dict[str, object]],
    ) -> LlmCompletionResponse:
        nonlocal step
        step += 1
        responses = [
            LlmCompletionResponse(
                choices=[
                    LlmChoice(
                        message=LlmMessage(
                            tool_calls=[
                                LlmToolCall(
                                    id="c1",
                                    function=LlmToolFunction(
                                        name="get_task_result",
                                        arguments=json.dumps({"task_id": "t-1"}),
                                    ),
                                )
                            ]
                        )
                    )
                ]
            ),
            LlmCompletionResponse(
                choices=[
                    LlmChoice(
                        message=LlmMessage(
                            tool_calls=[
                                LlmToolCall(
                                    id="c2",
                                    function=LlmToolFunction(
                                        name="evaluate_math",
                                        arguments=json.dumps({"expression": "15 * 3"}),
                                    ),
                                )
                            ]
                        )
                    )
                ]
            ),
            LlmCompletionResponse(
                choices=[
                    LlmChoice(
                        message=LlmMessage(
                            tool_calls=[
                                LlmToolCall(
                                    id="c3",
                                    function=LlmToolFunction(
                                        name="save_training_sample",
                                        arguments=json.dumps(
                                            {
                                                "task_id": "t-1",
                                                "prompt": "15 * 3",
                                                "model_response": "40",
                                                "corrected_response": "45",
                                            }
                                        ),
                                    ),
                                )
                            ]
                        )
                    )
                ]
            ),
            LlmCompletionResponse(
                choices=[
                    LlmChoice(
                        message=LlmMessage(
                            tool_calls=[
                                LlmToolCall(
                                    id="c4",
                                    function=LlmToolFunction(
                                        name="search_similar_tasks",
                                        arguments=json.dumps(
                                            {
                                                "query": "15 * 3",
                                                "exclude_task_id": "t-1",
                                            }
                                        ),
                                    ),
                                )
                            ]
                        )
                    )
                ]
            ),
            LlmCompletionResponse(
                choices=[
                    LlmChoice(
                        message=LlmMessage(
                            tool_calls=[
                                LlmToolCall(
                                    id="c5",
                                    function=LlmToolFunction(
                                        name="evaluate_math",
                                        arguments=json.dumps({"expression": "15 * 4"}),
                                    ),
                                )
                            ]
                        )
                    )
                ]
            ),
            LlmCompletionResponse(
                choices=[
                    LlmChoice(
                        message=LlmMessage(
                            tool_calls=[
                                LlmToolCall(
                                    id="c6",
                                    function=LlmToolFunction(
                                        name="save_training_sample",
                                        arguments=json.dumps(
                                            {
                                                "task_id": "t-2",
                                                "prompt": "15 * 4",
                                                "model_response": "55",
                                                "corrected_response": "60",
                                            }
                                        ),
                                    ),
                                )
                            ]
                        )
                    )
                ]
            ),
        ]
        if step <= len(responses):
            return responses[step - 1]
        return LlmCompletionResponse(
            choices=[
                LlmChoice(
                    message=LlmMessage(
                        content="45. Дополнительно исправлена 1 похожая задача."
                    )
                )
            ]
        )

    settings = AgentSettings(api_key="test-key", max_steps=8)
    database = DatabaseSettings(username="u", password="p")
    result = asyncio.run(
        handle_task_dislike("t-1", "", settings, database, fake_complete)
    )
    assert [sample.task_id for sample in saved_samples] == ["t-1", "t-2"]
    assert [sample.corrected_response for sample in saved_samples] == ["45", "60"]
    assert len(result.tool_calls) == 6
    assert "45" in result.reply
