"""Offline checks for the test-llm command."""

import pytest

from microcore.__main__ import main


@pytest.mark.parametrize(
    "path, reason", [("./missing.env", "does not exist"), (".", "is not a file")]
)
def test_invalid_env_file_stops_before_configuration(
    path, reason, tmp_path, monkeypatch, mocker, capsys
):
    monkeypatch.chdir(tmp_path)
    configure = mocker.patch("microcore.configure")
    llm = mocker.patch("microcore.llm", return_value="Paris")

    assert main(["test-llm", path]) == 1
    assert f'[FAIL]: File "{path}" {reason}' in capsys.readouterr().out
    configure.assert_not_called()
    llm.assert_not_called()


def test_existing_env_file_with_home_prefix(tmp_path, monkeypatch, mocker):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    (tmp_path / ".env").touch()
    configure = mocker.patch("microcore.configure")
    llm = mocker.patch("microcore.llm")

    assert main(["test_llm", "~/.env", "hello"]) == 0
    assert configure.call_args.kwargs["DOT_ENV_FILE"] == str(tmp_path / ".env")
    llm.assert_called_once_with("hello")
