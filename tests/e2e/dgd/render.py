# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Render a nightly DGD or AIPerf Job template for one KVCR mode.

Templates load from this directory, so their includes resolve. ``--mode``
selects native or guard, and each ``--var name=value`` sets another template
input, such as ``dgd_name``, the DGD's name. A template that uses an input it
was not given, without a default, fails to render.

    python render.py n01-dgd.yaml --mode guard --var dgd_name=kvcr-n01 \\
        --var dynamo_arm64_image=... --var benchmark_run=local > n01-guard.yaml
"""

import argparse
import sys
from collections.abc import Mapping
from pathlib import Path

import jinja2
import yaml

ROOT = Path(__file__).resolve().parent


def render(template: str, mode: str, variables: Mapping[str, str]) -> str:
    """Render ``template``, a path relative to this directory."""
    env = jinja2.Environment(
        loader=jinja2.FileSystemLoader(ROOT),
        undefined=jinja2.StrictUndefined,
        keep_trailing_newline=True,
    )
    text = env.get_template(template).render(variables, mode=mode)
    list(yaml.safe_load_all(text))
    return text


def variable(text: str) -> tuple[str, str]:
    """Parse a ``--var`` argument."""
    name, separator, value = text.partition("=")
    if not separator or not name.isidentifier():
        raise argparse.ArgumentTypeError(f"expected name=value, got {text!r}")
    return name, value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("template", type=Path)
    parser.add_argument("--mode", required=True, choices=["native", "guard"])
    parser.add_argument(
        "--var",
        type=variable,
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="another template input; repeat for each",
    )
    args = parser.parse_args()
    variables = dict(args.var)
    if "mode" in variables:
        parser.error("set mode with --mode")
    try:
        template = args.template.resolve().relative_to(ROOT).as_posix()
        sys.stdout.write(render(template, args.mode, variables))
    except (ValueError, jinja2.TemplateError, yaml.YAMLError) as error:
        sys.exit(f"{args.template}: {error}")


if __name__ == "__main__":
    main()
