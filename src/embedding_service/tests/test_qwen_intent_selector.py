import pytest

from app.qwen_intent_selector import QwenIntentSelector


def test_reads_qwen_settings_from_explicit_dotenv(tmp_path, monkeypatch):
    monkeypatch.delenv("QWEN_API_KEY", raising=False)
    monkeypatch.delenv("QWEN_MODEL", raising=False)
    monkeypatch.delenv("QWEN_CHAT_COMPLETIONS_URL", raising=False)
    monkeypatch.delenv("QWEN_TIMEOUT_SECONDS", raising=False)
    monkeypatch.delenv("QWEN_MAX_TOKENS", raising=False)

    env_file = tmp_path / ".env"
    env_file.write_text(
        "\ufeff# Qwen settings\n"
        "export QWEN_API_KEY=\"test-secret-key\" # inline comment\n"
        "QWEN_MODEL='custom-qwen'\n"
        "QWEN_CHAT_COMPLETIONS_URL=http://localhost:9000/v1/\n"
        "QWEN_TIMEOUT_SECONDS=15.5\n"
        "QWEN_MAX_TOKENS=512\n",
        encoding="utf-8",
    )

    selector = QwenIntentSelector(env_path=env_file)

    assert selector.api_key == "test-secret-key"
    assert selector.model == "custom-qwen"
    assert selector.endpoint == "http://localhost:9000/v1/chat/completions"
    assert selector.timeout == 15.5
    assert selector.max_tokens == 512


def test_process_env_overrides_dotenv(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text("QWEN_API_KEY=from-file\nQWEN_MODEL=file-model\n", encoding="utf-8")

    monkeypatch.setenv("QWEN_API_KEY", "from-env")
    monkeypatch.delenv("QWEN_MODEL", raising=False)

    selector = QwenIntentSelector(env_path=env_file)

    assert selector.api_key == "from-env"
    assert selector.model == "file-model"


def test_falls_back_to_default_env_path_when_cwd_has_none(tmp_path, monkeypatch):
    monkeypatch.delenv("QWEN_API_KEY", raising=False)
    cwd_dir = tmp_path / "cwd"
    cwd_dir.mkdir()
    default_env = tmp_path / "repo" / ".env"
    default_env.parent.mkdir()
    default_env.write_text("QWEN_API_KEY=from-default-root\n", encoding="utf-8")

    monkeypatch.chdir(cwd_dir)
    monkeypatch.setattr("app.qwen_intent_selector._DEFAULT_ENV_PATH", default_env)

    selector = QwenIntentSelector()

    assert selector.api_key == "from-default-root"


def test_cwd_dotenv_overrides_default_env_path(tmp_path, monkeypatch):
    monkeypatch.delenv("QWEN_API_KEY", raising=False)
    cwd_dir = tmp_path / "cwd"
    cwd_dir.mkdir()
    (cwd_dir / ".env").write_text("QWEN_API_KEY=from-cwd\n", encoding="utf-8")

    default_env = tmp_path / "repo" / ".env"
    default_env.parent.mkdir()
    default_env.write_text("QWEN_API_KEY=from-default-root\n", encoding="utf-8")

    monkeypatch.chdir(cwd_dir)
    monkeypatch.setattr("app.qwen_intent_selector._DEFAULT_ENV_PATH", default_env)

    selector = QwenIntentSelector()

    assert selector.api_key == "from-cwd"


def test_missing_api_key_raises_runtime_error(tmp_path, monkeypatch):
    monkeypatch.delenv("QWEN_API_KEY", raising=False)
    empty_env = tmp_path / ".env"
    empty_env.write_text("# empty\n", encoding="utf-8")

    selector = QwenIntentSelector(env_path=empty_env)

    with pytest.raises(RuntimeError, match="QWEN_API_KEY"):
        selector.select_intent("Can I join?", [{"intent_id": "A", "intent_name": "A"}])
