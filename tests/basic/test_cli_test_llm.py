"""
Tests for the `python -m microcore test-llm` command's argument handling.
"""

from microcore.__main__ import test_llm as run_test_llm


def test_test_llm_missing_env_file_reports_clear_error(tmp_path, capsys):
    missing = tmp_path / "does-not-exist.env"

    assert run_test_llm(str(missing)) == 1

    output = capsys.readouterr().out
    assert "does not exist" in output
    assert str(missing) in output
    # Must not fall through to a misleading LLM configuration error.
    assert "LLM_API_KEY" not in output


def test_test_llm_env_file_is_directory_reports_clear_error(tmp_path, capsys):
    assert run_test_llm(str(tmp_path)) == 1

    output = capsys.readouterr().out
    assert "does not exist" in output
    assert "LLM_API_KEY" not in output
