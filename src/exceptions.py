class InferenceError(RuntimeError):
    """Сообщить о невозможности выполнить предсказание модели."""


class AgentUnavailableError(RuntimeError):
    """Сообщить о недоступности или отсутствии настроек LLM-провайдера."""


class AgentExecutionError(RuntimeError):
    """Сообщить о некорректном ответе агента или превышении лимита шагов."""
