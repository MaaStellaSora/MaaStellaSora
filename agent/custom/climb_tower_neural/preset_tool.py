"""Compile ID-based deployment targets using this package's local catalog."""
from collections import Counter, defaultdict
from functools import lru_cache
import json
from pathlib import Path

from .name_matching import (
    catalogue_title_matches, clean_name, identity_key, is_anonymous_non_target, match_name,
)
from .pool_identity import pool_contract
from .paths import data_path
from .language import catalog_name_field, catalog_name_fields, normalize_language


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


@lru_cache(maxsize=1)
def _character_names():
    return read(data_path("character_name_catalog.json"))["characters"]


def character_id_from_name(name, language):
    """Resolve a header independently of whether its potential catalogue exists."""
    field, key = catalog_name_field(language), clean_name(name)
    return next((row["character_id"] for row in _character_names()
        if row.get(field) and clean_name(row[field]) == key), None)


def character_potentials(catalog, character_id, role):
    role_type = "master" if role == 1 else "assist"
    return [row for row in catalog["potentials"]
            if row["character_id"] == character_id and role_type in row["roles"]]


def _catalog_rarity(row):
    if row["item_stype"] == 42:
        return "core"
    return "rare" if row["item_rarity"] == 1 else "common"


def complete_character_catalogue(rows):
    return Counter(map(_catalog_rarity, rows)) == {"core": 4, "rare": 3, "common": 9}


def bag_member_character_id(member, language, catalog):
    """Recover a weak header from two distinct core/rare catalogue matches.

    Raw text votes only on a unique exact name; confirmed text keeps fuzzy matching.
    A character vote never confirms a known card.
    The reader uses the same vote before deciding which names need strict OCR.
    """
    name_field = catalog_name_field(language)
    character_id = character_id_from_name(member.get("name"), language)
    if character_id is not None:
        return character_id
    role_type = "master" if member["role"] == 1 else "assist"
    aliases = defaultdict(list)
    for row in catalog["potentials"]:
        kind = _catalog_rarity(row)
        if role_type in row["roles"] and kind in {"core", "rare"} and row.get(name_field):
            aliases[clean_name(row[name_field])].append(dict(row, role=member["role"], rarity_class=kind))
    votes = defaultdict(set)
    for card in member["cards"]:
        if card.get("rarity_class") not in {"core", "rare", ""}:
            continue
        if card.get("name_confirmed"):
            matches = match_name(card.get("name"), aliases, role=member["role"],
                                 rarity=card.get("rarity_class") or None, party_bound=True).items
        else:
            matches = [row for row in aliases.get(clean_name(card.get("name")), ())
                       if not card.get("rarity_class") or row["rarity_class"] == card["rarity_class"]]
        if len(matches) == 1:
            row = matches[0]
            votes[row["character_id"]].add(row["potential_id"])
    ranked = sorted(votes, key=lambda key: len(votes[key]), reverse=True)
    if ranked and len(votes[ranked[0]]) >= 2 and (len(ranked) == 1 or len(votes[ranked[0]]) > len(votes[ranked[1]])):
        return ranked[0]
    return None


def _remaining_card(card, cards, known, field):
    """Only distinct exact names can exclude a sibling from the same quality."""
    kind = card["rarity_class"]
    remaining = {clean_name(row.get(field)): row for row in known if _catalog_rarity(row) == kind}
    for other in cards:
        if other is card or other["rarity_class"] != kind:
            continue
        if not other.get("name_confirmed") or remaining.pop(clean_name(other["name"]), None) is None:
            return None
    return next(iter(remaining.values())) if len(remaining) == 1 and "" not in remaining else None


def compile_bag_preset(party, language, catalog):
    """Compile the three 16-card bags BagPresetReader has confirmed; unknown IDs stay explicitly null.

    One unresolved title can be resolved by catalogue elimination. Uncatalogued members
    use display-slot identities; their OCR names are observations, not identities.
    """
    language = normalize_language(language)
    name_field = catalog_name_field(language)
    catalog_fields = (*catalog_name_fields(), "catalog_id_namespace",
                      "region_validation_status", "cn_server_id_equivalence_verified")

    def resolve(name, available, kind):
        aliases = defaultdict(list)
        for row in available:
            if _catalog_rarity(row) == kind and row.get(name_field):
                aliases[clean_name(row[name_field])].append(dict(row, role=1, rarity_class=kind))
        result = match_name(name, aliases, rarity=kind, party_bound=True)
        matches = result.items or catalogue_title_matches(
            name, (item for items in aliases.values() for item in items), name_field)
        return matches[0] if len(matches) == 1 else None

    members, recognition, inventory = [], [], []
    for member in party:
        role, cards = member["role"], member["cards"]
        character_id = bag_member_character_id(member, language, catalog)
        known = character_potentials(catalog, character_id, role)
        catalogue_complete = complete_character_catalogue(known)
        if not catalogue_complete and not member["header_confirmed"]:
            raise ValueError(f"Role {role} uncatalogued character header lacks trusted matching evidence")
        targets, named, card_items = [], {}, []
        for index, card in enumerate(cards):
            kind, name = card["rarity_class"], card.get("name", "")
            deferred = card.get("name_deferred")
            excluded_peers = False
            if catalogue_complete:
                confirmed = card.get("name_confirmed") and clean_name(name)
                if card["target_level"] and not (deferred or confirmed):
                    raise ValueError(f"角色{role}目标潜能名称缺少独立确认。")
                match = resolve(name, known, kind) if confirmed and not deferred else None
                if match is None and (deferred or card["target_level"]):
                    match = _remaining_card(card, cards, known, name_field)
                    if match is None:
                        raise ValueError(f"角色{role}卡片{index + 1}无法按同品质唯一确定名称：{name}")
                    excluded_peers = True
            else:
                if deferred or not clean_name(name):
                    raise ValueError(f"角色{role}库外潜能缺少可见名称文本。")
                match = None
            item = dict(potential_id=match["potential_id"] if match else None,
                local_identity=None, character_id=character_id, role=role,
                rarity_class=kind, target_level=card["target_level"], **{name_field: name or None})
            if match:
                item.update({key: match[key] for key in catalog_fields if key in match})
                if excluded_peers:
                    item.update(identity_basis="unique_remaining_catalogue_card", bag_name=name)
            elif not catalogue_complete:
                item.update(local_identity=f"bag-slot:{role}:{kind}:{index}",
                    local_identity_namespace="bag_role_rarity_display_index",
                    identity_basis="bag_role_rarity_display_index", provisional=True,
                    bag_display_index=index, bag_name=name, name_confirmed=bool(card.get("name_confirmed")))
            key = identity_key(item)
            if key is not None:
                if key in named:
                    raise ValueError(f"角色{role}背包重复潜能行：{name}")
                named[key] = item
            card_items.append(item)
        if catalogue_complete:
            for row in sorted(known, key=lambda row: row["potential_id"]):
                observed = named.get(row["potential_id"])
                item = dict(potential_id=row["potential_id"], character_id=character_id, role=role,
                    rarity_class=_catalog_rarity(row), target_level=observed["target_level"] if observed else 0,
                    **{key: row[key] for key in catalog_fields if key in row})
                (targets if item["rarity_class"] != "core" or item["target_level"] else recognition).append(item)
        else:
            for item in card_items:
                (targets if item["rarity_class"] != "core" or item["target_level"] else recognition).append(item)
        for card, item in zip(cards, card_items):
            if card["level"]:
                name = item[name_field] if item.get("identity_basis") == "unique_remaining_catalogue_card" else card.get("name")
                inventory.append(dict(item, name=name or None, level=card["level"],
                    anonymous=identity_key(item) is None or is_anonymous_non_target(item),
                    level_basis="bag_level_OCR", identity_confirmed=identity_key(item) is not None and not item.get("provisional", False)))
        members.append(dict(role=role, character_id=character_id, **{name_field: member["name"]},
            character_id_namespace="JP_artifact" if character_id is not None else None,
            local_character_identity=f"bag:{role}:{clean_name(member['name'])}",
            local_potential_catalogue=not catalogue_complete, targets=targets,
            catalogue_order={}))  # Always empty, but part of the stored preset content and its key.
    pools, identities, order_evidence = pool_contract(members, language)
    return dict(name="游戏当前背包目标", language=language,
        pools=pools, pool_identity_order=identities, pool_order_evidence=order_evidence,
        party=members, recognition_catalog=recognition, initial_inventory=inventory,
        bag_party=[dict(role=member["role"], obtained_count=member["obtained_count"]) for member in party])
