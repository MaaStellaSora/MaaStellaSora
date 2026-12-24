"""Preset potential identities and their locale-sensitive name lookup."""
from collections import defaultdict
from types import MappingProxyType

from .language import catalog_name_field, catalog_name_fields
from .name_matching import clean_name, identity_key, match_name


def _preset_items(preset):
    for position, member in enumerate(preset["party"], 1):
        role = member.get("role", position)
        for target in member["targets"]:
            yield dict(target, role=role, character_id=member.get("character_id", target.get("character_id"))), int(role)
    for item in preset.get("recognition_catalog", ()):
        yield dict(item), item.get("role")


class PotentialNameIndex:
    """Known cards by name; one uncatalogued teammate's bag slots stay separate."""

    def __init__(self, preset):
        self.name_field = catalog_name_field(preset.get("language"))
        local_roles = {int(member["role"]) for member in preset["party"] if member.get("local_potential_catalogue")}
        catalogue = {}
        provisional_items = []
        self._known_names = defaultdict(list)
        self._known_local_names = defaultdict(list)
        name_fields = catalog_name_fields()
        for entry, role in _preset_items(preset):
            identity = identity_key(entry)
            if identity is None:
                continue
            item = dict(entry, role=role, identity=identity, quality=1 if entry["rarity_class"] == "rare" else 2)
            catalogue[identity] = item
            if item.get("provisional") and len(local_roles) == 1:
                provisional_items.append(item)
                continue
            for field in name_fields:
                if not entry.get(field):
                    continue
                key = clean_name(entry[field])
                if item not in self._known_names[key]:
                    self._known_names[key].append(item)
                if field == self.name_field and item not in self._known_local_names[key]:
                    self._known_local_names[key].append(item)
        self.catalogue = MappingProxyType(catalogue)
        self.provisional_items = tuple(provisional_items)

    def local_exact(self, name):
        return self._known_local_names.get(clean_name(name), ())

    def match_known(self, name, *, role=None, rarity=None):
        return match_name(name, self._known_names, role=role, rarity=rarity,
                          preferred=self._known_local_names, party_bound=True)

    def known_candidates(self, name, *, role=None, rarity=None):
        return [item for item in self.match_known(name, role=role, rarity=rarity).items
                if rarity is None or item["rarity_class"] == rarity]
