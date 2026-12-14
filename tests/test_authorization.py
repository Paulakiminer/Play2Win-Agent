import unittest

from play2win.ranked_play_authorization import ranked_authorization_checked, ranked_input_allowed, set_ranked_authorization


class RankedAuthorizationTests(unittest.TestCase):
    def base_config(self):
        return {"game_mode": "ranked", "runtime_mode": "automation"}

    def test_dashboard_authorization_enables_both_gates(self):
        config = self.base_config()
        set_ranked_authorization(config, True)
        self.assertTrue(config["ranked_automation_permitted"])
        self.assertTrue(config["ranked_rules_authorize_automation"])
        self.assertTrue(ranked_input_allowed(config))

    def test_unchecking_disables_both_gates(self):
        config = self.base_config()
        set_ranked_authorization(config, True)
        set_ranked_authorization(config, False)
        self.assertFalse(config["ranked_automation_permitted"])
        self.assertFalse(config["ranked_rules_authorize_automation"])
        self.assertFalse(ranked_input_allowed(config))

    def test_old_repo_config_stays_disabled_until_checkbox_is_checked(self):
        config = self.base_config()  # Both flags absent in old configs.
        self.assertFalse(ranked_input_allowed(config))
        set_ranked_authorization(config, True)
        self.assertTrue(ranked_input_allowed(config))

    def test_partial_legacy_authorization_is_shown_unchecked(self):
        config = self.base_config()
        config["ranked_automation_permitted"] = True
        self.assertFalse(ranked_authorization_checked(config))
        self.assertFalse(ranked_input_allowed(config))
        set_ranked_authorization(config, True)
        self.assertTrue(ranked_authorization_checked(config))
        self.assertTrue(ranked_input_allowed(config))

    def test_ranked_permission_does_not_enable_practice_or_observation(self):
        config = self.base_config()
        set_ranked_authorization(config, True)
        config["game_mode"] = "practice"
        self.assertFalse(ranked_input_allowed(config))
        config["game_mode"] = "ranked"
        self.assertFalse(ranked_input_allowed(config, "observation"))


if __name__ == "__main__":
    unittest.application()
