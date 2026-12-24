"""Resolve the active game's language and its catalogue name field."""
import json

from .paths import data_path


_LOCALES = json.loads(data_path("locales.json").read_text(encoding="utf-8"))
_CATALOG_NAME_ALIASES = tuple(_LOCALES.pop("catalog_name_alias_fields"))
SUPPORTED_LANGUAGES = tuple(_LOCALES)
_ALIASES = {alias: language for language, entry in _LOCALES.items() for alias in entry["aliases"]}


def normalize_language(language):
    """Leave unknown values unchanged so the task entry can reject them."""
    return _ALIASES.get(language, language)


def configured_language(context):
    """Read the region the active resource declares on the shared event node."""
    node = context.get_node_data("星塔_节点_进行对话选择_agent") or {}
    return normalize_language(node.get("attach", {}).get("lang_type", "cn"))


def catalog_name_field(language):
    """Preserve the existing Japanese fallback for incomplete preset metadata."""
    return _LOCALES.get(normalize_language(language), _LOCALES["jp"])["catalog_name_field"]


def catalog_name_fields():
    """Keep configured names and existing aliases without enabling extra servers."""
    return tuple(dict.fromkeys((*_CATALOG_NAME_ALIASES,
        *(entry["catalog_name_field"] for entry in _LOCALES.values()))))
