import asyncio
import tempfile
import unittest
from pathlib import Path

import agent


class AgentContractTests(unittest.TestCase):
    def test_tool_contracts_have_required_json_schema_fields(self):
        for name in ("generate_ideas", "write_content", "format_draft"):
            contract = agent.TOOL_CONTRACTS[name]
            self.assertEqual(contract.parameters["type"], "object")
            self.assertIn("required", contract.parameters)
            self.assertIn("properties", contract.parameters)
            self.assertFalse(contract.parameters["additionalProperties"])

    def test_validation_rejects_unknown_fields(self):
        contract = agent.TOOL_CONTRACTS["generate_ideas"]
        with self.assertRaises(agent.ToolValidationError):
            agent.validate_json_schema(contract, {"topic": "AI agents", "extra": "bad"})

    def test_redaction_removes_pii_and_secrets(self):
        payload = {
            "text": "email me at user@example.com, call +1 555-123-4567, api_key=abc123"
        }
        redacted = agent.redact_pii(payload)
        self.assertNotIn("user@example.com", redacted["text"])
        self.assertNotIn("555-123-4567", redacted["text"])
        self.assertNotIn("abc123", redacted["text"])

    def test_model_routing_uses_multiple_models(self):
        routes = {route["model"] for route in agent.MODEL_ROUTES.values()}
        self.assertGreaterEqual(len(routes), 2)

    def test_memory_store_persists_and_compacts(self):
        async def scenario():
            with tempfile.TemporaryDirectory() as tmp:
                store = agent.SessionMemoryStore(Path(tmp), max_turns=2)
                await store.append_turn("session-1", "user", "first")
                await store.append_turn("session-1", "assistant", "second")
                await store.append_turn("session-1", "user", "third")
                state = await store.load("session-1")
                self.assertEqual(len(state.turns), 2)
                self.assertIn("first", state.compacted_summary)

        asyncio.run(scenario())


if __name__ == "__main__":
    unittest.main()
