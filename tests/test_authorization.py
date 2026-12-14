import unittest

from play2win.authorization import ranked_authorization_checked, ranked_input_allowed, set_ranked_authorization


class RankedAuthorizationTests(unittest.TestCase):
    def base_config(self):
        return {"game_mode": "ranked", "runtime_mode": "automation"}

    def test_single_dashboard_consent_enables_both_gates(self):
        config = self.base_config()
        set_ranked_authorization(config, True)
        self.assertTrue(config["ranked_automation_permitted"])
        self.assertTrue(config["ranked_rules_authorize_automation"])
        self.assertTrue(ranked_input_allowed(config))

    def test_unchecking_disables_input(self):
        config = self.base_config()
        set_ranked_authorization(config, True)
        set_ranked_authorization(config, False)
        self.assertFalse(ranked_input_allowed(config))

    def test_partial_legacy_authorization_is_shown_unchecked(self):
        config = self.base_config()
        config["ranked_automation_permitted"] = True
        self.assertFalse(ranked_authorization_checked(config))
        set_ranked_authorization(config, True)
        self.assertTrue(ranked_authorization_checked(config))
        self.assertTrue(ranked_input_allowed(config))

    def test_practice_and_observation_never_enable_ranked_input(self):
        config = self.base_config()
        set_ranked_authorization(config, True)
        config["game_mode"] = "practice"
        self.assertFalse(ranked_input_allowed(config))
        config["game_mode"] = "ranked"
        self.assertFalse(ranked_input_allowed(config, "observation"))


if __name__ == "__main__":
    unittest.main()
