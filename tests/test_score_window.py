import unittest

from play2win.attempt_database import AttemptStore


class ScoreWindowTests(unittest.TestCase):
    def setUp(self):
        self.store = AttemptStore(":memory:")

    def tearDown(self):
        self.store.close()

    def test_exact_hours_count_attempt_rows_not_frames_or_audit_events(self):
        now = 100_000.0
        start = now - 8 * 3600
        attempts = [
            (1, start - 1, start, 100, 1, "ranked", "complete", "boundary.png"),
            (2, now - 10, now, 50, 1, "ranked", "complete", "result.png"),
            (3, now - 3600, now - 3600, 999, 0, "ranked", "complete", "unverified.png"),
            (4, start - 20, start - 1, 900, 1, "ranked", "complete", "old.png"),
            (5, now, now + 1, 800, 1, "ranked", "complete", "future.png"),
        ]
        self.store.db.executemany(
            "INSERT INTO attempts(id,started_at,ended_at,score,score_verified,mode,status,result_image_path) "
            "VALUES(?,?,?,?,?,?,?,?)",
            attempts,
        )
        # Multiple captured frames and audit readings belong to one attempt;
        # neither table may multiply that attempt's score in the aggregation.
        self.store.db.executemany(
            "INSERT INTO frames(attempt_id,timestamp,score) VALUES(?,?,?)",
            [(2, now - 8, 50), (2, now - 6, 50), (2, now - 4, 50)],
        )
        self.store.db.executemany(
            "INSERT INTO events(attempt_id,timestamp,kind,detail) VALUES(?,?,?,?)",
            [(2, now - 8, "score_audit", "frame 1"), (2, now - 6, "score_audit", "frame 2")],
        )
        self.store.db.commit()

        result = self.store.score_window_stats(8, "ranked", now)

        self.assertEqual(result["window_start"], start)
        self.assertEqual(result["window_end"], now)
        self.assertEqual(result["completed_attempts"], 3)
        self.assertEqual(result["verified_attempts"], 2)
        self.assertEqual(result["unverified_attempts"], 1)
        self.assertEqual(result["verified_points"], 150)

    def test_window_rejects_nonpositive_or_overlong_hour_ranges(self):
        with self.assertRaises(ValueError):
            self.store.score_window_stats(0, "ranked", 100_000)
        with self.assertRaises(ValueError):
            self.store.score_window_stats(721, "ranked", 100_000)


if __name__ == "__main__":
    unittest.application()