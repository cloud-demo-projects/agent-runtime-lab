import json
import logging
import unittest

from observability.telemetry import log_event


class TelemetryTests(unittest.TestCase):
    def test_structured_run_log_contains_ids_and_metrics_not_prompts(self) -> None:
        with self.assertLogs("nutrition_agent", level="INFO") as captured:
            log_event(
                logging.INFO,
                "agent.run.completed",
                run_id="run-123",
                input_tokens=25,
                output_tokens=10,
                tool_calls=1,
            )

        payload = json.loads(captured.records[0].getMessage())
        self.assertEqual(payload["event"], "agent.run.completed")
        self.assertEqual(payload["run_id"], "run-123")
        self.assertEqual(payload["input_tokens"], 25)
        self.assertNotIn("prompt", payload)


if __name__ == "__main__":
    unittest.main()
