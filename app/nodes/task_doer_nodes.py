from app.hitl import parse_approval
from app.states.task_doer_agent_state import TaskDoerAgent, TesterResult, ResultCode, TaskDoerAgentContext, TaskPlan
from app.tools.task_doer_tools import python_code_executer
from app.planning.decomposer import TaskDecomposer
from app.planning.react import ReAct
from langgraph.types import Command, interrupt
from langgraph.graph import END
from langgraph.runtime import Runtime
from langchain_ollama import ChatOllama
from langchain.messages import ToolMessage
from typing import Literal, List, Callable
from uuid import uuid4

OLLAMA_RAW_MODEL = ChatOllama(model="gemma4:12b", base_url="http://localhost:11434", num_ctx=16384, num_predict=4096, temperature=0.1, streaming=False)

decomposer = TaskDecomposer(model = OLLAMA_RAW_MODEL)
ReActFramwork = ReAct(model=OLLAMA_RAW_MODEL, tools=[python_code_executer], max_iteration=3)
TESTER_MODEL = ChatOllama(model="gemma4:12b", base_url="http://localhost:11434", num_ctx=16384, num_predict=2048, temperature=0.1, streaming=False, reasoning=False)
CODE_WRITER = OLLAMA_RAW_MODEL.with_structured_output(ResultCode)
CODE_FIXER = OLLAMA_RAW_MODEL.with_structured_output(ResultCode)

def getting_task(state: TaskDoerAgent, runtime: Runtime[TaskDoerAgentContext]):
    print("In the 'getting_task' node")
    user_id = runtime.context.user_id
    
    print("user_id", user_id)
    namespace = (user_id, "memories")
    
    memories = runtime.store.search(namespace, limit=20)
    previus_memories = [memroy.value["data"] for memroy in memories]
    print("memories", previus_memories, '\n', 10*"=", '\n')
        
    plan: TaskPlan = decomposer.task_decomposer(title=state["task"], description=state["description"], previus_memoris=previus_memories) if len(previus_memories) > 0 else decomposer.task_decomposer(title=state["task"], description=state["description"], previus_memoris=None)
    
    print(10*'=', "Plan" , 10*'=', '\n', plan)
    prompt = f"""
    I have a task that requires the following steps to be completed.
    
    Plan:
    {TaskPlan.model_validate(plan).model_dump(mode="json")}
    """
    
    return Command(update={"prompt": prompt, "tester_result": None, "result_code": None, "plan": TaskPlan.model_validate(plan).model_dump(mode="json")}, goto="write_code")

def write_code(state: TaskDoerAgent):
    print("In the 'write_code' node")
    
    observation = None
    step_result: List[dict] = []
    for idx, item in enumerate(state.get("plan")["steps"]):
        result = ReActFramwork(item, observation)
        observation = result
        state["current_step"] = idx + 1
        step_result.append(result)
        
    state["step_results"] = step_result
    state["latest_observation"] = observation
    wirte_code_prompt: str = f"""
    write the final code based on:
    Plan:
    {state.get("plan")}
    
    Plan Results:
    {step_result}
    """
    final_code = CODE_WRITER.invoke(wirte_code_prompt)
    
    return Command(update={"current_step": state["current_step"], "step_results": step_result, "latest_observation": observation, "result_code": ResultCode.model_validate(final_code).model_dump(mode="json")}, goto="test_code")

def code_fixer(state: TaskDoerAgent):
    print("In code_fixer node")
    fixed_result = CODE_FIXER.invoke(state.get("prompt"))
    return Command(update={"result_code": ResultCode.model_validate(fixed_result).model_dump(mode="json")}, goto="test_code")
    
from langchain.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

def test_code(state: TaskDoerAgent):
    print("In the 'test_code' node")

    code = state.get("result_code", {}).get("code")

    if not code:
        raise ValueError("No generated code found in result_code")

    # 1. Initialize models
    tool_model = TESTER_MODEL.bind_tools([python_code_executer])
    structured_model = TESTER_MODEL.with_structured_output(TesterResult)

    # 2. Prepare messages
    messages = [SystemMessage(content=f"""
                              You are an expert Code Testing Agent.

                              Your task is to test the generated code against the original requirements.

                              Instructions:
                              1. Analyze the requirements and generated code.
                              2. Execute the code using python_code_executer.
                              3. Evaluate normal cases, edge cases, and potential failures.
                              4. Compare actual and expected results.
                              5. Identify bugs and explain their causes.
                              6. Do NOT modify or fix the generated code.
                              7. Do NOT install libraries or dependencies.
                              8. Skip requirements that need unavailable libraries and report them.
                              9. Do not attempt to fix execution errors.

                              Original Task:
                              {state.get('task')}

                              Description:
                              {state.get('description')}

                              Generated Code:
                              {code}

                             You MUST use the available execution tool to test the code."""),
                HumanMessage(content="Execute and test the generated code.")]

    # 3. Request tool execution
    tool_response = tool_model.invoke(messages)

    # IMPORTANT: Append AIMessage before ToolMessage
    messages.append(tool_response)

    # 4. Execute requested tools
    if tool_response.tool_calls:
        for tool_call in tool_response.tool_calls:

            if tool_call["name"] == "python_code_executer":
                try:
                    tool_result = python_code_executer.invoke(
                        tool_call["args"]
                    )
                except Exception as e:
                    tool_result = f"Execution Error: {str(e)}"

                messages.append(
                    ToolMessage(
                        content=str(tool_result),
                        tool_call_id=tool_call["id"]
                    )
                )

    # 5. Generate structured testing report
    messages.append(HumanMessage(content="""
                                 Based on the execution results, generate the final testing report.
                                 Return the result strictly according to the TesterResult schema.
                                 """))

    response = structured_model.invoke(messages)

    response_dict = TesterResult.model_validate(response).model_dump(mode="json")

    print(10 * "*", "TESTER RESULT", 10 * "*")
    print(response_dict)

    # 6. Determine next node
    has_issues = any(bool(response_dict.get(issue)) for issue in ["syntactic_issue", "logic_issue"])

    attempt = state.get("attempt") or 0

    if (has_issues or not response_dict.get("result")) and attempt < 2:
        print("I have problem in generated code now got to the fixer node")
        return Command(
            update={"prompt": f"""Generated Code: {code}
                    Testing Results: {response_dict}
                    Fix the identified issues and return corrected code according to the ResultCode schema. """, "tester_result": response_dict, "attempt": attempt + 1}, goto="code_fixer")

    return Command(update={"tester_result": response_dict}, goto="human_decision")

def human_decision(state: TaskDoerAgent):

    print("You are in human decision")

    code = (state.get("result_code") or {}).get("code")

    decision = interrupt({
        "code": code,
        "question": "Do you approve this code?",
        "options": ["yes", "no"],
        "description": "If you reject the code, please provide feedback."
    })

    if isinstance(decision, bool):
        approved = decision
        feedback = ""

    elif isinstance(decision, dict):

        answer = decision.get("approved", False)

        approved = (answer if isinstance(answer, bool) else parse_approval(answer))

        feedback = str(decision.get("feedback") or "").strip()

    else:

        approved = parse_approval(decision)

        feedback = ""

    if approved:

        return Command(update={}, goto="show_result")

    prompt = state.get("prompt") or ""

    if feedback:

        prompt = f"{prompt}\nFeedback:\n{feedback}"

    return Command(update={"prompt": prompt}, goto="write_code")


def show_result(state: TaskDoerAgent, runtime: Runtime[TaskDoerAgentContext]):
    user_id = runtime.context.user_id
    namespace = (user_id, "memories")
    memory_id = str(uuid4())
    memory_data = {"data": state.get('result_code')['code']}
    runtime.store.put(namespace, memory_id, memory_data)
    
    print("You are in show_result node")

    result_code = state.get("result_code")['code'] or {}

    print(result_code)

    return Command(update={}, goto=END)
