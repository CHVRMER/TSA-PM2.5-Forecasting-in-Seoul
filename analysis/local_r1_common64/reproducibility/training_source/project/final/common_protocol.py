"""The fixed twelve-location common-model experiment, separate from LOSO."""

DEFAULT_TARGETS = (
    "KR:111274", "KR:823632", "KR:131416", "KR:633463",
    "KR:534463", "KR:632441", "KR:632491", "KR:735117",
    "KR:336491", "KR:422141", "KR:221253", "KR:339122",
)

DESIGN = "common12_train_exclude_all_eval_target_only_v1"


def validate_targets(targets):
    if not isinstance(targets, (list, tuple)) or len(targets) != 12 or len(set(targets)) != 12:
        raise ValueError("The common-model experiment requires twelve distinct explicit targets")
    if any(not isinstance(key, str) or not key.startswith("KR:") for key in targets):
        raise ValueError("Common-model targets must be domestic station keys")
    return sorted(targets)
