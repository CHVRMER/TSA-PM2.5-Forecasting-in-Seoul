"""Fixed common-model experiments (12 or 64 locations), separate from LOSO."""

DEFAULT_TARGETS = (
    "KR:111274", "KR:823632", "KR:131416", "KR:633463",
    "KR:534463", "KR:632441", "KR:632491", "KR:735117",
    "KR:336491", "KR:422141", "KR:221253", "KR:339122",
)

DESIGN = "common12_train_exclude_all_eval_target_only_v1"

# cohorts/targets64_v3: team v2 roster with 속초 금호동 KR:632461 -> 강릉 옥천동 KR:632132.
# KR:831481 and KR:632132 are input stations outside the frozen 120-target list.
TARGETS64 = (
    "KR:111274", "KR:131114", "KR:131117", "KR:131196",
    "KR:131341", "KR:131343", "KR:131392", "KR:131416",
    "KR:131472", "KR:131571", "KR:131601", "KR:131611",
    "KR:131612", "KR:132991", "KR:221212", "KR:221253",
    "KR:238120", "KR:238124", "KR:238142", "KR:238182",
    "KR:238377", "KR:238441", "KR:238451", "KR:324148",
    "KR:336223", "KR:336452", "KR:336461", "KR:336471",
    "KR:336481", "KR:336491", "KR:339122", "KR:339312",
    "KR:422141", "KR:437117", "KR:437123", "KR:437131",
    "KR:437156", "KR:437202", "KR:437591", "KR:525112",
    "KR:525171", "KR:533114", "KR:534424", "KR:534433",
    "KR:534461", "KR:534462", "KR:534463", "KR:534491",
    "KR:534501", "KR:632132", "KR:632161", "KR:632441",
    "KR:632491", "KR:632511", "KR:633131", "KR:633463",
    "KR:735117", "KR:735124", "KR:735131", "KR:735151",
    "KR:735181", "KR:823632", "KR:831153", "KR:831481",
)
DESIGN64 = "common64_v3_train_exclude_all_eval_target_only_v1"


def design_for(targets):
    return DESIGN64 if len(targets) == 64 else DESIGN


def validate_targets(targets):
    if not isinstance(targets, (list, tuple)) or len(targets) not in (12, 64) or len(set(targets)) != len(targets):
        raise ValueError("The common-model experiment requires 12 or 64 distinct explicit targets")
    if len(targets) == 64 and set(targets) != set(TARGETS64):
        raise ValueError("A 64-target common run must use TARGETS64 (cohorts/targets64_v3)")
    if any(not isinstance(key, str) or not key.startswith("KR:") for key in targets):
        raise ValueError("Common-model targets must be domestic station keys")
    return sorted(targets)
