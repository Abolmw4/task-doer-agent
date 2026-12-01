from app.hitl import parse_approval
from app.states.task_doer_agent_state import TaskDoerAgent, TesterResult, ResultCode, TaskDoerAgentContext, TaskPlan
from app.tools.task_doer_tools import python_code_executer
from app.planning.decomposer import TaskDecomposer
from app.planning.react import ReAct
from app.utils.util import logger
from langgraph.types import Command, interrupt
from langgraph.graph import END
from langgraph.runtime import Runtime
from langchain_ollama import ChatOllama
from langchain.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from typing import Literal, List, Callable
from uuid import uuid4

OLLAMA_RAW_MODEL = ChatOllama(model="gemma4:12b", base_url="http://localhost:11434", num_ctx=16384, num_predict=4096, temperature=0.1, streaming=False)

decomposer = TaskDecomposer(model = OLLAMA_RAW_MODEL)
ReActFramwork = ReAct(model=OLLAMA_RAW_MODEL, tools=[python_code_executer], max_iteration=3)
TESTER_MODEL = ChatOllama(model="gemma4:12b", base_url="http://localhost:11434", num_ctx=16384, num_predict=4096, temperature=0.1, streaming=False, reasoning=False)
FIXER_MODEL = ChatOllama(model="gemma4:12b", base_url="http://localhost:11434", num_ctx=16384, num_predict=8192, temperature=0.1, streaming=False, reasoning=False)
CODE_WRITER = OLLAMA_RAW_MODEL.with_structured_output(ResultCode)
CODE_FIXER = FIXER_MODEL.with_structured_output(ResultCode, include_raw=True)

def getting_task(state: TaskDoerAgent, runtime: Runtime[TaskDoerAgentContext]):
    logger.info("In the 'getting_task' node")
    user_id = runtime.context.user_id
    
    print("user_id", user_id)
    namespace = (user_id, "memories")
    
    memories = runtime.store.search(namespace, limit=20)
    previus_memories = [memroy.value["data"] for memroy in memories]
    # print("memories", previus_memories, '\n', 10*"=", '\n')
    logger.info(f"\nMemories:\n{previus_memories[-1][:200]}\n")
        
    plan: TaskPlan = decomposer.task_decomposer(title=state["task"], description=state["description"], previus_memoris=previus_memories) if len(previus_memories) > 0 else decomposer.task_decomposer(title=state["task"], description=state["description"], previus_memoris=None)
    
    
    logger.info(f"\nPla:n\n{plan}")
    prompt = f"""
    I have a task that requires the following steps to be completed.
    
    Plan:
    {TaskPlan.model_validate(plan).model_dump(mode="json")}
    """
    
    return Command(update={"prompt": prompt, "tester_result": None, "result_code": None, "plan": TaskPlan.model_validate(plan).model_dump(mode="json")}, goto="write_code")

def write_code(state: TaskDoerAgent):
    logger.info("In the 'write_code' node")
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
                              """), HumanMessage(content=f"""Fix the code now and return the COMPLETE corrected code.""")]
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

    # 1. Initialize models
    tool_model = TESTER_MODEL.bind_tools([python_code_executer])
    structured_model = TESTER_MODEL.with_structured_output(TesterResult)

    # 2. Prepare messages
    messages = [SystemMessage(content=f"""
                                You are a Code Testing Agent.

                                Your ONLY goal is to find two kinds of errors in the generated code:
                                1. Syntactic errors: syntax errors, indentation errors, undefined names, wrong imports, and exceptions raised when the code runs.
                                2. Logic errors: the code runs but does not do what the task requires (wrong results, missing requirements, unhandled edge cases that the task implies).

                                Instructions:
                                1. Read the requirements and the generated code.
                                2. Execute the code using python_code_executer.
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
                                {state.get('title')}
                                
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

    # print(10 * "*", "TESTER RESULT", 10 * "*")
    logger.info(f"\nTESTER RESULT\n{response_dict}")
    # print(response_dict)

    # 6. Determine next node
    has_issues = True
    for issue in ["syntactic_issue", "logic_issue"]:
        if response_dict.get('result') and response_dict.get(issue) == 'None' or '' or None:
            has_issues = False
    # has_issues = any(bool(response_dict.get(issue)) for issue in ["syntactic_issue", "logic_issue"])

    attempt = state.get("attempt") or 0

    if (has_issues or not response_dict.get("result")) and attempt < 2:
        # print("I have problem in generated code now got to the fixer node")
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
    
    return Command(update={"prompt": prompt}, goto="code_fixer")


def show_result(state: TaskDoerAgent, runtime: Runtime[TaskDoerAgentContext]):
    user_id = runtime.context.user_id
    namespace = (user_id, "memories")
    memory_id = str(uuid4())
    memory_data = {"data": state.get('result_code')['code']}
    runtime.store.put(namespace, memory_id, memory_data)
    
    print("You are in show_result node")
    logger.info("You are in show_result node")

    result_code = state.get("result_code")['code'] or {}

    print(result_code)

    return Command(update={}, goto=END)
