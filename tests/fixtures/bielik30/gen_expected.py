#!/usr/bin/env python3
"""Regenerate the Bielik v3.0 (official SpeakLeash template) goldens in this directory.

Renders `templates/bielik.jinja` the way Hugging Face `transformers` renders a chat template
(`ImmutableSandboxedEnvironment`, `trim_blocks`, `lstrip_blocks`, a `tojson` filter that is
`json.dumps(x, ensure_ascii=False, indent=…, separators=…, sort_keys=…)`, `raise_exception`),
with plain `jinja2` (no `transformers` needed):

    python3 -I tests/fixtures/bielik30/gen_expected.py

Writes `<case>.hf.txt` for every case below. Re-run only when a case or the template changes.
"""
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
TEMPLATE = HERE.parent.parent.parent / "templates" / "bielik.jinja"

WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Pogoda dla miasta (°C)",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string", "description": "Miasto, np. Kraków"}},
            "required": ["city"],
        },
    },
}

CASES = {
    # A tools request (`tojson(indent=4)`), thinking off (closed prefill).
    "tools_thinking_off": {
        "messages": [{"role": "user", "content": "Jaka jest pogoda w Krakowie?"}],
        "tools": [WEATHER],
        "enable_thinking": False,
    },
    # A system message plus tools, thinking on.
    "system_tools_thinking_on": {
        "messages": [
            {"role": "system", "content": "Jesteś pomocnym asystentem."},
            {"role": "user", "content": "Pogoda w Gdańsku?"},
        ],
        "tools": [WEATHER],
        "enable_thinking": True,
    },
}


def main():
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    def raise_exception(msg):
        raise ValueError(msg)

    def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators,
                          sort_keys=sort_keys)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    tmpl = env.from_string(TEMPLATE.read_text(encoding="utf-8"))
    for name, case in CASES.items():
        out = tmpl.render(
            messages=case["messages"],
            tools=case["tools"],
            enable_thinking=case["enable_thinking"],
            add_generation_prompt=True,
            bos_token="<s>",
            eos_token="<|im_end|>",
        )
        path = HERE / f"{name}.hf.txt"
        path.write_text(out, encoding="utf-8")
        print(f"wrote {path.name} ({len(out)} chars)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
