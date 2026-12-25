import subprocess
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from app.graph import workflow
from app.nodes import task_doer_nodes as nodes
from app.tools import task_doer_tools as tools
from app.states.task_doer_agent_state import ResultCode, TesterResult, TaskPlan, PlanStep, TaskDoerAgentContext


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.state = {
            "code_id": "test",
            "task": "Print hello",
            "description": "Print hello",
            "prompt": "Print hello",
            "result_code": ResultCode(code="print('hello')").model_dump(mode="json"),
            "tester_result": None,
            "plan": None,
            "current_step": 0,
            "step_results": None,
            "latest_observation": None,
            "attempt": 0,
        }
        self.review = TesterResult(
            result=True, description="Correct",
            syntactic_issue=None, logic_issue=None,
        )
        self.model = MagicMock()
        self.writer = MagicMock()
        self.writer.invoke.return_value = ResultCode(code="print('hello')")
        self.reviewer = MagicMock()
        self.reviewer.invoke.return_value = self.review
        self.model.with_structured_output.side_effect = lambda schema: (
            self.writer if schema is ResultCode else self.reviewer
        )
        self.model.bind_tools.return_value.invoke.return_value = SimpleNamespace(tool_calls=[])

    def test_no_tool_call_and_null_issues_reach_approval(self):
        with patch.object(nodes, "TESTER_MODEL", self.model), \
             patch.object(nodes, "get_mcp_tools", return_value=[tools.python_code_executer]):
            result = nodes.test_code(self.state)
        self.assertEqual(result.goto, "human_decision")
        self.assertEqual(result.update["tester_result"], self.review.model_dump(mode="json"))

    def test_failed_review_retries_even_without_issue_text(self):
        self.review.result = False
        with patch.object(nodes, "TESTER_MODEL", self.model), \
             patch.object(nodes, "get_mcp_tools", return_value=[tools.python_code_executer]):
            self.assertEqual(nodes.test_code(self.state).goto, "code_fixer")

    def test_boolean_rejection_does_not_require_dictionary(self):
        with patch.object(nodes, "interrupt", return_value=False):
            self.assertEqual(nodes.human_decision(self.state).goto, "code_fixer")

    def test_generated_input_cannot_block(self):
        fake_result = SimpleNamespace(returncode=0, stdout="EOFError: EOF when reading a line\n", stderr="")
        with patch.object(tools.subprocess, "run", return_value=fake_result) as run:
            result = tools.python_code_executer.invoke({"code": "input('Move: ')"})
        self.assertIn("EOFError", result)
        self.assertIs(run.call_args.kwargs["stdin"], subprocess.DEVNULL)

    def test_generated_infinite_loop_times_out(self):
        with patch.object(tools, "EXECUTION_TIMEOUT", 0.1), \
             patch.object(tools.subprocess, "run", side_effect=[
                 subprocess.TimeoutExpired(cmd="docker", timeout=0.1),
                 SimpleNamespace(returncode=0, stdout="", stderr=""),
             ]):
            result = tools.python_code_executer.invoke({"code": "while True: pass"})
        self.assertIn("timed out", result)

    def test_generated_main_guard_and_output(self):
        fake_result = SimpleNamespace(returncode=0, stdout="hello\n", stderr="")
        with patch.object(tools.subprocess, "run", return_value=fake_result):
            result = tools.python_code_executer.invoke({"code": "if __name__ == '__main__': print('hello')"})
        self.assertEqual(result, "hello\n")

    def test_reject_revise_then_approve_finishes_without_parallel_writes(self):
        graph = workflow.compile(checkpointer=InMemorySaver())
        config = {"configurable": {"thread_id": "test"}}
        context = TaskDoerAgentContext(user_id="test-user")

        decomposer = MagicMock()
        decomposer.task_decomposer.return_value = TaskPlan(
            goal="Print hello",
            steps=[PlanStep(id="1", description="Write code", expected_output="prints hello")],
        )
        react = MagicMock(return_value={
            "status": "True", "result": "done", "observation": [], "iteration": 1,
        })
        fixer = MagicMock()
        fixer.invoke.return_value = {
            "parsed": ResultCode(code="print('hello fixed')"),
            "raw": SimpleNamespace(response_metadata={}, content=""),
        }

        with patch.object(nodes, "decomposer", decomposer), \
             patch.object(nodes, "get_react_framework", return_value=react), \
             patch.object(nodes, "CODE_WRITER", self.writer), \
             patch.object(nodes, "CODE_FIXER", fixer), \
             patch.object(nodes, "TESTER_MODEL", self.model), \
             patch.object(nodes, "get_mcp_tools", return_value=[tools.python_code_executer]):
            result = graph.invoke(self.state, config=config, context=context)
            self.assertIn("__interrupt__", result)
            result = graph.invoke(Command(resume={"approved": "no", "feedback": "Try again"}), config=config, context=context)
            self.assertIn("__interrupt__", result)
            result = graph.invoke(Command(resume={"approved": "yes"}), config=config, context=context)
        self.assertNotIn("__interrupt__", result)
        self.assertEqual(self.writer.invoke.call_count, 1)
        self.assertEqual(fixer.invoke.call_count, 1)
        self.assertIn("Try again", result["prompt"])


if __name__ == "__main__":
    unittest.main()
