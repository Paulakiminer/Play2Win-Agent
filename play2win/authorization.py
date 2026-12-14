"""Consistent Ranked-input authorization checks for all entry points."""

from __future__ import annotations


def ranked_input_allowed(config: dict, runtime_mode: str | None = None) -> bool:
    """Return whether the user authorized Ranked taps in the selected mode.

    Both flags are required. The dashboard's single, plainly worded consent
    checkbox updates both together so a user never has to discover a hidden
    second switch in config.json.
    """
    mode = runtime_mode or config.get("runtime_mode", "observation")
    return (
        ranked_authorization_checked(config)
        and config.get("game_mode", "ranked") == "ranked"
        and mode in ("automation", "ai")
    )


def ranked_authorization_checked(config: dict) -> bool:
    """Whether both persisted authorization flags are currently enabled."""
    return (
        bool(config.get("ranked_automation_permitted", False))
        and bool(config.get("ranked_rules_authorize_automation", False))
    )


def set_ranked_authorization(config: dict, enabled: bool) -> bool:
    """Apply the dashboard's explicit rules-confirmation and consent toggle."""
    value = bool(enabled)
    config["ranked_automation_permitted"] = value
    config["ranked_rules_authorize_automation"] = value
    return value
