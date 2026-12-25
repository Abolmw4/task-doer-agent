from typing import List, Optional
from langchain_ollama import ChatOllama
from langchain_core.tools import StructuredTool
from langchain.messages import ToolMessage
from app.tools.task_doer_tools import tool_result_to_text
from app.utils.util import logger, run_async


class ReAct:
    def __init__(
        self,
        model: ChatOllama,
        tools: Optional[List[StructuredTool]] = None,
        max_iteration: int = 2,
        max_observation_length: int = 150,
    ) -> None:
        tools = tools or []
        self.ract_model = model.bind_tools(tools) if tools else model
        self.max_iteration = max_iteration
        self.max_observation_lenght = max_observation_length
        self.tools = {tool.name: tool for tool in tools}

    def __call__(self, *args):
        step, previous_observations = args

        messages = [{"role": "system",
                     "content": """
                     You are a ReAct(Reason, Action, Observation) agent.

                     your job is to execute the given task step.

                     you do this based on this cycle:

                     1. Reason about the current step.
                     2. Select the appropirate tool if necessary.
                     3. Observe the tool result.
                     4. Decide whether the expected output was achived.
                     5. Continue or finish

                     Do not expose private chain-of-thought.
                     Provide concise progress summaries.

                     If the task is complete, provide the final result.
                     If you cannot complete it, explain the problem
                     """}, {"role": "user",
                            "content": f"""
                            Current step:
                            id:{step.get('id')}
                            description:{step.get('description')}
                            expected_value:{step.get('expected_output')}
                            Previous observations:
                            {previous_observations}
                            """}]
        observations = []
        for iteration in range(self.max_iteration):
            response = self.ract_model.invoke(messages)
            messages.append(response)
            if not response.tool_calls:
                content = tool_result_to_text(response.content)
                return {"status": "True",
                        "result": content,
                        "observation": observations,
                        "iteration": iteration + 1}

            for tool_call in response.tool_calls:
                tool_name, tool_args, tool_id = tool_call.get("name"), tool_call.get("args"), tool_call.get("id")
                if tool_name not in self.tools:
                    logger.error(f"Unknown tool: {tool_name}")
                    raise ValueError(f"Unknown tool: {tool_name}")
                logger.info(f"tool_name: {tool_name}")
                logger.info(f"tool_args: {tool_args}")
                # MCP-backed LangChain tools only expose an async coroutine,
                # so invoke through a bridge from this synchronous graph node.
                too_result = tool_result_to_text(run_async(self.tools[tool_name].ainvoke(tool_args)))
                logger.info(f"\nstep:\n {step}\n")
                logger.info(f"\ntool result:\n {too_result}\n")
                truncated_result = too_result[:self.max_observation_lenght] if len(too_result) > self.max_observation_lenght else too_result
                observation = f"""code / statment: {tool_args}
                                  observation: {truncated_result}"""

                observations.append(truncated_result)

                messages.append(ToolMessage(content=str(observation), tool_call_id=tool_id, name=tool_name))

        return {"status": "True", "result": "Maximum ReAct iteration reached.", "observation": observations, "iteration": self.max_iteration}
