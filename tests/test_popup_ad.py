import unittest

from play2win.popup_handler import PopupMonitor


class PopupAdClassificationTests(unittest.TestCase):
    def test_learn_more_and_close_labels_identify_ad(self):
        self.assertEqual(
            PopupMonitor._classify_text("Greek sponsored content Learn More Close Learn More", True),
            "advertisement",
        )

    def test_contest_notice_keeps_its_existing_classification(self):
        self.assertEqual(
            PopupMonitor._classify_text("There is no active contest", True),
            "no_active_contest",
        )

    def test_learn_more_alone_is_not_enough_to_call_a_popup_an_ad(self):
        self.assertIsNone(PopupMonitor._classify_text("Learn More", False))


if __name__ == "__main__":
    unittest.application()
