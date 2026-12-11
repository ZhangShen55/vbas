"""按 TOML 表覆盖字段，生成压测实例的独立配置。"""
from datetime import date, time
import json
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib


def _value(value):
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, (date, time)):
        return value.isoformat()
    if isinstance(value, list):
        return "[" + ", ".join(map(_value, value)) + "]"
    if isinstance(value, dict):
        return "{ " + ", ".join(f"{_value(key)} = {_value(item)}" for key, item in value.items()) + " }"
    raise TypeError(f"Unsupported TOML value: {type(value).__name__}")


def private_config(source: Path, destination: Path, *, root=None, **tables):
    with source.open("rb") as stream:
        config = tomllib.load(stream)
    # 顶层和子表可能有同名字段，例如检测与增强各自的 Device。
    config.update(root or {})
    for table, values in tables.items():
        config.setdefault(table, {}).update(values)

    def serialize(data, path=()):
        for key, value in data.items():
            if not isinstance(value, dict):
                yield f"{_value(key)} = {_value(value)}"
        for key, table in data.items():
            if isinstance(table, dict):
                keys = (*path, _value(key))
                yield "\n[" + ".".join(keys) + "]"
                yield from serialize(table, keys)

    destination.write_text("\n".join(serialize(config)) + "\n", encoding="utf-8")
