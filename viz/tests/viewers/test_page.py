"""Viewer pages work offline: templates load only vendored scripts, which exist with their licenses, and the
written page inlines them (knee_viz/viewers/page.py)."""

import json
import re

import pytest

from knee_viz.viewers import page

VENDOR = page.STATIC / 'vendor'
TEMPLATES = sorted(p.name for p in page.TEMPLATES.glob('*.html'))


def test_the_templates_are_there():
    assert TEMPLATES == ['demo.html', 'explorer.html', 'multi_pose.html', 'robust.html', 'skel.html']


@pytest.mark.parametrize('template', TEMPLATES)
def test_template_loads_nothing_from_the_network(template):
    text = (page.TEMPLATES / template).read_text()
    assert not re.search(r'(src|href)\s*=\s*["\']?(https?:)?//', text), 'remote script, style or font'
    assert page.DATA_MARK in text
    scripts = re.findall(r'<script src="([^"]+)"', text)
    styles = re.findall(r'<link rel="stylesheet" href="([^"]+)"', text)
    assert scripts and page.static_files(template) == scripts + styles
    assert all(
        name.startswith(('vendor/', 'shared/', 'explorer/')) and (page.STATIC / name).is_file()
        for name in scripts + styles
    )


@pytest.mark.parametrize('library', ['three', 'd3'])
def test_each_vendored_library_keeps_its_license(library):
    folder = VENDOR / library
    assert (folder / 'LICENSE').read_text().strip()
    assert list(folder.glob('*.js'))


def test_vendored_versions_are_the_ones_the_pages_used():
    assert 'const e="128"' in (VENDOR / 'three' / 'three.min.js').read_text()  # t.REVISION=e
    assert 'version="7.9.0"' in (VENDOR / 'd3' / 'd3.min.js').read_text()


def test_inline_page_holds_data_and_scripts(tmp_path):
    out = page.write_page(tmp_path / 'p.html', 'robust.html', {'a': [1, None]})
    text = out.read_text()
    assert 'window.DATA={"a":[1,null]};' in text
    assert '<script src=' not in text and '<link' not in text and page.DATA_MARK not in text
    assert (VENDOR / 'd3' / 'd3.min.js').read_text() in text


def test_web_folder_fetches_its_data(tmp_path):
    index = page.write_web(tmp_path / 'web', 'demo.html', {'b': 2})
    assert index.read_text() == (page.TEMPLATES / 'demo.html').read_text()
    assert json.loads((tmp_path / 'web' / 'data.json').read_text()) == {'b': 2}
    for name in page.static_files('demo.html'):
        assert (tmp_path / 'web' / name).read_bytes() == (page.STATIC / name).read_bytes()
