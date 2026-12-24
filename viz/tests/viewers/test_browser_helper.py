"""The Chrome helper starts a hung or crashed Chrome again, and gives up after TRIES starts."""

import subprocess

import browser
import pytest


def fake_chrome(tmp_path, failures: int, monkeypatch):
    """A stand-in for Chrome that crashes on its first starts and then prints a page. Returns the file counting them."""
    count, script = tmp_path / 'starts', tmp_path / 'chrome'
    count.write_text('')
    script.write_text(
        f'#!/bin/sh\nprintf x >> "{count}"\n[ $(wc -c < "{count}") -gt {failures} ] || exit 2\n'
        'echo "<body>page</body>"\necho "INFO:CONSOLE Uncaught ReferenceError" >&2\n'
    )
    script.chmod(0o755)
    monkeypatch.setenv('CHROME', str(script))
    return count


def test_a_crashed_chrome_is_started_again(tmp_path, monkeypatch):
    count = fake_chrome(tmp_path, 1, monkeypatch)
    dom, errors = browser.open_page(tmp_path / 'page.html', '', tmp_path / 'profile')
    assert 'page' in dom and len(count.read_text()) == 2
    assert errors, 'a script error of the page is reported, not tried again'


def test_a_chrome_that_never_starts_fails_the_test(tmp_path, monkeypatch):
    count = fake_chrome(tmp_path, 99, monkeypatch)
    with pytest.raises(subprocess.CalledProcessError):
        browser.open_page(tmp_path / 'page.html', '', tmp_path / 'profile')
    assert len(count.read_text()) == browser.TRIES
