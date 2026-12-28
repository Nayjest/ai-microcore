import os
import subprocess
import sys
from unittest.mock import patch

import pytest

from microcore.ui import info, debug, error, ask_yn


# An empty NO_COLOR means "not set" (https://no-color.org)
@pytest.mark.parametrize("no_color, has_colors", [("1", False), ("", True)])
def test_no_color(no_color, has_colors):
    script = (
        "import logging, microcore.ui as ui;"
        "print(ui.red('red text'));"
        "ui.error('error text');"
        "logging.basicConfig();"
        "logging.getLogger().warning(ui.yellow('log text'))"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        env={**os.environ, "NO_COLOR": no_color},
        capture_output=True,
        text=True,
        check=True,
    )
    output = result.stdout + result.stderr
    assert all(text in output for text in ("red text", "error text", "log text"))
    assert ("\x1b[" in output) == has_colors


def test_info():
    with patch("builtins.print") as mock_print:
        info("Test message")
        args, _ = mock_print.call_args
        assert "Test message" in args[0]


def test_debug():
    with patch("builtins.print") as mock_print:
        debug("Debug message")
        args, _ = mock_print.call_args
        assert "Debug message" in args[0]


def test_error():
    with patch("builtins.print") as mock_print:
        error("Error message")
        args, _ = mock_print.call_args
        assert "Error message" in args[0]


def test_ask_yn_yes():
    with patch("builtins.input", return_value="y"):
        assert ask_yn("Confirm?") is True


def test_ask_yn_no():
    with patch("builtins.input", return_value="n"):
        assert ask_yn("Confirm?") is False


@pytest.mark.skipif(os.name != "posix", reason="Requires a POSIX terminal")
def test_multiline_paste_cannot_confirm_next_prompt():
    import pty
    import select

    def read_until(marker):
        output = b""
        while marker not in output:
            assert select.select([master], [], [], 15)[0], output
            output += os.read(master, 4096)

    master, slave = pty.openpty()
    script = (
        "from microcore.ui import ask, ask_yn; " "print(ask('Model?'), ask_yn('Save?'))"
    )
    try:
        with subprocess.Popen(
            [sys.executable, "-c", script], stdin=slave, stdout=slave, stderr=slave
        ) as process:
            try:
                os.write(master, b"partial\ny\n")
                read_until(b"Please enter one line at a time.")
                os.write(master, b"model\n")
                read_until(b"Save?")
                os.write(master, b"n\n")
                read_until(b"model False")
                assert process.wait(timeout=5) == 0
            finally:
                if process.poll() is None:
                    process.kill()
    finally:
        os.close(master)
        os.close(slave)


def test_piped_answers_remain_separate():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from microcore.ui import ask; print(ask('A'), ask('B'))",
        ],
        input="first\nsecond\n",
        capture_output=True,
        text=True,
        check=True,
    )
    assert "first second" in result.stdout
