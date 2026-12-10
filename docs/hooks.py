"""MkDocs hook: the configuration reference must name every key of CONFIG_SCHEMA (HSEMHS/src/Config.jl).

A key missing from docs/configuration.md is a warning, so `mkdocs build --strict` (and Read the Docs with
`fail_on_warning`) fails until the page is updated.
"""
import logging
import os
import re

log = logging.getLogger("mkdocs.hooks.config_reference")
SECTION = re.compile(r'^    "(\w+)" => \[')
KEY = re.compile(r'"(\w+)" =>')


def schema(path):
    """{section: [keys]} of CONFIG_SCHEMA, read from the Julia source."""
    out, sec, inside = {}, None, False
    for line in open(path, encoding="utf-8"):
        if line.startswith("const CONFIG_SCHEMA"):
            inside = True
            continue
        if not inside:
            continue
        if line.startswith("]"):
            break
        m = SECTION.match(line)
        if m:
            sec = m.group(1)
            out[sec] = []
            continue
        if sec:
            out[sec] += KEY.findall(line.split("#")[0])
    return out


def on_page_markdown(markdown, page, config, **kwargs):
    if page.file.src_uri != "configuration.md":
        return markdown
    src = os.path.join(os.path.dirname(config["config_file_path"]), "HSEMHS", "src", "Config.jl")
    parts = re.split(r"^## ", markdown, flags=re.M)
    for sec, keys in schema(src).items():
        body = next((p for p in parts if p.startswith(f"`[{sec}]`")), None)
        if body is None:                     # sections documented together at the end of the page
            body = next((p for p in parts if f"`[{sec}]`" in p), "")
        missing = [k for k in keys if f"`{k}`" not in body]
        if missing:
            log.warning("configuration.md: [%s] does not document %s", sec, ", ".join(missing))
    return markdown
