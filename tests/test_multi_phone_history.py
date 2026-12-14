import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from play2win.score_digit_recognition import scan_pending_screenshots
from play2win.attempt_database import AttemptStore


class MultiPhoneHistoryTests(unittest.TestCase):
    def test_custom_window_aggregates_distinct_phone_databases(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = [Path(directory) / "phone_a.sqlite3", Path(directory) / "phone_b.sqlite3"]
            for path, score in zip(paths, (125, 275)):
                store = AttemptStore(path)
                store.db.execute(
                    "INSERT INTO attempts(id,started_at,ended_at,score,score_verified,mode,status) "
                    "VALUES(1,?,?,?,?,?,?)", (99_000, 99_900, score, 1, "ranked", "complete"))
                store.db.commit()
                store.close()
            result = AttemptStore.score_window_stats_from_paths_readonly(
                [paths[0], paths[1], paths[0]], 8, "ranked", 100_000)
            self.assertEqual(result["phone_databases"], 2)
            self.assertEqual(result["verified_points"], 400)
            self.assertEqual(result["verified_attempts"], 2)
            self.assertEqual(result["completed_attempts"], 2)

    def test_disconnected_phone_review_queue_requires_retained_screenshot(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "phone.sqlite3"
            screenshot = Path(directory) / "results" / "attempt_1_result.png"
            screenshot.parent.mkdir()
            screenshot.write_bytes(b"retained")
            store = AttemptStore(path)
            store.db.executemany(
                "INSERT INTO attempts(id,started_at,ended_at,score,score_verified,mode,status,result_image_path) "
                "VALUES(?,?,?,?,?,?,?,?)",
                [(1, 1, 2, None, 0, "ranked", "complete", str(screenshot)),
                 (2, 1, 2, None, 0, "ranked", "complete", None)])
            store.db.commit()
            store.close()
            items = AttemptStore.unverified_score_queue_from_path_readonly(path)
            self.assertEqual([item["id"] for item in items], [1])
            self.assertEqual(items[0]["image_source"], "result")

    def test_batch_ocr_keeps_manual_score_matches_separate_per_phone(self):
        class Reader:
            def read_ranked_candidate(self, _frame):
                return 555, "ocr", "test candidate"

            def verification_evidence(self, _source, _score):
                return ()

        with tempfile.TemporaryDirectory() as directory:
            image = Path(directory) / "result.png"
            self.assertTrue(cv2.imwrite(str(image), np.zeros((24, 24, 3), dtype=np.uint8)))
            items = [
                {"id": 1, "_database_key": "phone-a", "result_image_path": str(image), "image_source": "result"},
                {"id": 1, "_database_key": "phone-b", "result_image_path": str(image), "image_source": "result"},
            ]
            result = scan_pending_screenshots(
                items, Reader(), {"phone-a": {555: [7]}, "phone-b": {}})
            self.assertEqual([row["status"] for row in result], ["duplicate_match", "candidate_needs_review"])
            self.assertEqual(result[0]["matched_attempt_id"], 7)
            self.assertEqual([row["database_key"] for row in result], ["phone-a", "phone-b"])


if __name__ == "__main__":
    unittest.application()
