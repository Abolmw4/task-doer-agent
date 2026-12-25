from app.hitl import parse_approval
from app.states.task_doer_agent_state import TaskDoerAgent, TesterResult, ResultCode, TaskDoerAgentContext, TaskPlan
from app.tools.task_doer_tools import python_code_executer, task_doer_tolls, tool_result_to_text
from app.planning.decomposer import TaskDecomposer
from app.planning.react import ReAct
from app.utils.util import logger, run_async
from langgraph.types import Command, interrupt
from langgraph.graph import END
from langgraph.runtime import Runtime
from langchain_ollama import ChatOllama
from langchain_core.tools import BaseTool
from langchain.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from typing import Literal, List, Callable, Optional
from uuid import uuid4

# MCP tools are discovered lazily on first use so importing this module does
# not require running MCP servers.
MCP_TOOLS: Optional[List[BaseTool]] = None
ReActFramwork: Optional[ReAct] = None

OLLAMA_RAW_MODEL = ChatOllama(model="llama3.2:latest", base_url="http://localhost:11434", num_ctx=16384, num_predict=4096, temperature=0.1, streaming=False)

decomposer = TaskDecomposer(model = OLLAMA_RAW_MODEL)
TESTER_MODEL = ChatOllama(model="llama3.2:latest", base_url="http://localhost:11434", num_ctx=16384, num_predict=4096, temperature=0.1, streaming=False, reasoning=False)
FIXER_MODEL = ChatOllama(model="llama3.2:latest", base_url="http://localhost:11434", num_ctx=16384, num_predict=8192, temperature=0.1, streaming=False, reasoning=False)
CODE_WRITER = OLLAMA_RAW_MODEL.with_structured_output(ResultCode)
CODE_FIXER = FIXER_MODEL.with_structured_output(ResultCode, include_raw=True)


def get_mcp_tools() -> List[BaseTool]:
    global MCP_TOOLS
    if MCP_TOOLS is None:
        MCP_TOOLS = run_async(task_doer_tolls())
    return MCP_TOOLS


def get_react_framework() -> ReAct:
    global ReActFramwork
    if ReActFramwork is None:
        tools = get_mcp_tools()
        ReActFramwork = ReAct(model=OLLAMA_RAW_MODEL, tools=tools, max_iteration=3)
    return ReActFramwork


def getting_task(state: TaskDoerAgent, runtime: Runtime[TaskDoerAgentContext]):
    logger.info("In the 'getting_task' node")
    user_id = runtime.context.user_id

    print("user_id", user_id)
    namespace = (user_id, "memories")

    memories = []
    if runtime.store is not None:
        memories = runtime.store.search(namespace, limit=20)
    previus_memories = [memory.value.get("data") for memory in memories if isinstance(memory.value, dict) and memory.value.get("data")]
    if previus_memories:
        logger.info(f"\nMemories:\n{str(previus_memories[-1])[:200]}\n")
    else:
        logger.info("Nothing previous memories")

    plan: TaskPlan = decomposer.task_decomposer(
        title=state["task"],
        description=state["description"],
        previus_memoris=previus_memories if previus_memories else None,
    )
    plan_obj = plan if isinstance(plan, TaskPlan) else TaskPlan.model_validate(plan)
    plan_dict = plan_obj.model_dump(mode="json")

    logger.info(f"\nPlan: \n{plan_dict}")
    prompt = f"""
    I have a task that requires the following steps to be completed.
    
    Plan:
    {plan_dict}
    """

    return Command(update={"prompt": prompt, "tester_result": None, "result_code": None, "plan": plan_dict}, goto="write_code")


def write_code(state: TaskDoerAgent):
    logger.info("In the 'write_code' node")
    react_framework = get_react_framework()
    observation = None
    step_result: List[dict] = []
    current_step = state.get("current_step", 0)
    for idx, item in enumerate(state.get("plan")["steps"]):
        result = react_framework(item, observation)
        observation = result
        current_step = idx + 1
        step_result.append(result)

    write_code_prompt: str = f"""
    write the final code based on:
    Plan:
    {state.get("plan")}
    
    Plan Results:
    {step_result}
    """
    final_code = CODE_WRITER.invoke(write_code_prompt)
    result_code = final_code if isinstance(final_code, ResultCode) else ResultCode.model_validate(final_code)

    return Command(
        update={
            "current_step": current_step,
            "step_results": step_result,
            "latest_observation": observation,
            "result_code": result_code.model_dump(mode="json"),
        },
        goto="test_code",
    )


def code_fixer(state: TaskDoerAgent):
    logger.info("In code_fixer node")
    code_with_issue = state.get('result_code')['code']
    messages = [SystemMessage(content=f"""
                               You are a senior Python developer. You must fix the code based on the feedback.

                                Code:
                                {state.get('result_code')['code']}

                                Feedback:
                                {state.get('prompt')}

                                Rules:
                                1. Return the COMPLETE corrected code, from the first import to the last line, not only the part you changed.
                                2. Keep every part that is already correct exactly as it is.
                                3. Do NOT return a diff, a snippet, or only the fixed function.
                                4. Do NOT use placeholders such as '# rest of the code unchanged' or '...'.
                                5. Do NOT add explanations or markdown fences; put only the code in the code field.
                                6. The returned code must be ready to run as a single file.

                                Fix the identified issues and return the corrected code according to the ResultCode schema.
                              """), HumanMessage(content="""Fix the code now and return the COMPLETE corrected code.""")]
    fixed_code = None
    for _ in range(2):
        out = CODE_FIXER.invoke(messages)
        parsed = out.get("parsed")
        if parsed is not None and parsed.code:
            fixed_code = parsed.code
            break
        raw = out.get("raw")
        # print("code_fixer got no valid code | done_reason:", (getattr(raw, "response_metadata", {}) or {}).get("done_reason"), "| content:", repr(getattr(raw, "content", ""))[:200])
        logger.warning(f"code_fixer got no valid code | done_reason: {(getattr(raw, 'response_metadata', {}) or {}).get('done_reason')} | content: {repr(getattr(raw, 'content', ''))[:200]}")
    if fixed_code is None:
        # do not kill the graph: keep the previous code; test_code / attempt limit decide what happens next
        # print("code_fixer failed twice -> keeping the previous code")
        logger.warning("code_fixer failed twice -> keeping the previous code")
        fixed_code = code_with_issue
    return Command(update={"result_code": ResultCode(code=fixed_code).model_dump(mode="json")}, goto="test_code")


def test_code(state: TaskDoerAgent):
    logger.info("In the 'test_code' node")
    code = state.get("result_code", {}).get("code")

    if not code:
        logger.error("No generated code found in result_code")
        raise ValueError("No generated code found in result_code")

    # 1. Initialize models and discovered MCP tools
    mcp_tools = list(get_mcp_tools())
    if not mcp_tools:
        logger.warning("No MCP tools available; falling back to local python_code_executer")
        mcp_tools = [python_code_executer]
    tools_by_name = {tool.name: tool for tool in mcp_tools}
    tool_model = TESTER_MODEL.bind_tools(mcp_tools)
    structured_model = TESTER_MODEL.with_structured_output(TesterResult)

    # 2. Prepare messages
    messages = [SystemMessage(content=f"""
                                You are a Code Testing Agent.

                                Your ONLY goal is to find two kinds of errors in the generated code:
                                1. Syntactic errors: syntax errors, indentation errors, undefined names, wrong imports, and exceptions raised when the code runs.
                                2. Logic errors: the code runs but does not do what the task requires (wrong results, missing requirements, unhandled edge cases that the task implies).

                                Instructions:
                                1. Read the requirements and the generated code.
                                2. Execute the code.
                                3. Check normal cases and edge cases only to detect syntactic or logic errors.
                                4. Compare actual and expected results.
                                5. Report each error found and briefly explain its cause.
                                6. If you find no syntactic or logic error, report that the code passes.

                                Do NOT:
                                - Report style, naming, comments, performance, security, or readability issues.
                                - Suggest improvements, refactoring, or extra features.
                                - Modify or fix the generated code, or attempt to fix execution errors.
                                - Install libraries or dependencies. If a requirement needs an unavailable library, skip it and mention it.
                                - Download or install any library or dependency, ever.


                                Missing libraries:
                                If the code needs a library that is not installed, never download or install it.
                                If you can test the code without that library, do so; otherwise skip that part.
                                A missing library (ModuleNotFoundError) is NOT an error in the code, so do not report it.
                                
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
            tool_name = tool_call["name"]
            tool = tools_by_name.get(tool_name)
            try:
                if tool is None:
                    tool_result = f"Unknown tool: {tool_name}"
                else:
                    tool_result = run_async(tool.ainvoke(tool_call["args"]))
            except Exception as e:
                tool_result = f"Execution Error: {str(e)}"

            messages.append(
                ToolMessage(
                    content=tool_result_to_text(tool_result),
                    tool_call_id=tool_call["id"],
                    name=tool_name,
                )
            )

    # 5. Generate structured testing report
    messages.append(HumanMessage(content="""
                                 Based on the execution results, generate the final testing report.
                                 Return the result strictly according to the TesterResult schema.
                                 """))

    response = structured_model.invoke(messages)

    response_obj = response if isinstance(response, TesterResult) else TesterResult.model_validate(response)
    response_dict = response_obj.model_dump(mode="json")

    logger.info(f"\nTESTER RESULT\n{response_dict}")

    # 6. Determine next node
    has_issues = (
        not response_dict.get("result")
        or response_dict.get("syntactic_issue") not in (None, "", "None")
        or response_dict.get("logic_issue") not in (None, "", "None")
    )

    attempt = state.get("attempt") or 0

    if has_issues and attempt < 2:
        logger.warning("I have problem in generated code now got to the fixer node")
        return Command(
            update={"prompt": f"""
                    Feedback:
                    {response_dict.get('syntactic_issue')}
                    {response_dict.get('logic_issue')}
                    """, "tester_result": response_dict, "attempt": attempt + 1}, goto="code_fixer")

    return Command(update={"tester_result": response_dict}, goto="human_decision")


def human_decision(state: TaskDoerAgent):
    logger.info("You are in human decision")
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

    if feedback:

        prompt = f"Feedback:\n{feedback}"
    else:
        prompt = "Feedback:\nThe code was rejected. Please revise it."

    return Command(update={"prompt": prompt}, goto="code_fixer")


def show_result(state: TaskDoerAgent, runtime: Runtime[TaskDoerAgentContext]):
    user_id = runtime.context.user_id
    namespace = (user_id, "memories")
    memory_id = str(uuid4())
    result_code = (state.get("result_code") or {}).get('code') or ""
    memory_data = {"data": result_code}
    if runtime.store is not None:
        runtime.store.put(namespace, memory_id, memory_data)

    print("You are in show_result node")
    logger.info("You are in show_result node")

    print(result_code)

    return Command(update={}, goto=END)
