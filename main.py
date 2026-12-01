from app.observability import setup_phoenix
from openinference.instrumentation import using_attributes

# Initialize monitoring BEFORE importing graph
tracer_provider = setup_phoenix()

from app.graph import app
from uuid import uuid4
from app.hitl import parse_approval
from app.utils.util import logger
from app.states.task_doer_agent_state import TaskDoerAgent, TaskDoerAgentContext
from langgraph.types import Command
from typing import Dict, Any
from app.utils.util import logger

def run_agent(task_title: str, description: str):
    code_id = f"code-{uuid4().hex[:8]}"
    
    inital_state: TaskDoerAgent = {"code_id": code_id,
                                 "result_code":None,
                                 "task": task_title,
                                 "description": description,
                                 "prompt": None,
                                 "tester_result": None,
                                 "plan": None,
                                 "current_step":0,
                                 "step_results": None,
                                 "latest_observation": None}

    thread_id: str = f"task-doer-{uuid4().hex}"
    user_id = "user-101"
    logger.info(f"start agent for code_id: {code_id} and user_id {user_id}")
    # Use a new ID for each new task execution.
    config = {"configurable": {"thread_id": thread_id}, "run_name": "TaskDoerAgent", "tags": ["task-doer-agent", "ollama"], "metadata":{"agent": "TaskDoerAgent", "thread_id": thread_id}}
    context = TaskDoerAgentContext(user_id=user_id)
    with using_attributes(session_id=thread_id, metadata={"agent": "TaskDoerAgent", "model": "qwen3:8b", "task_title": task_title, "code_id": code_id}, tags=["task-doer"]):
        result: Dict[str, Any] = app.invoke(inital_state, config=config, context=context)
        while "__interrupt__" in result:
            inter = result["__interrupt__"][0].value
            print("\ncode", '\n', inter["code"], '\n')
            question = str(inter.get("question", "Do you approve this code?")).rstrip()
            approved = parse_approval(input(f"{question} (yes/no): "))
            feedback = "" if approved else input("Feedback: ").strip()
            result = app.invoke(Command(resume={"approved": approved, "feedback":feedback}), config=config, context=context)

    print("\n" + "=" * 60)
    print("Task Completed")
    print("=" * 60)
    tracer_provider.force_flush()
    return result

def main():
    print("=" * 60)
    print("       TaskDoerAgent - Interactive Mode")
    print("=" * 60)
    while True:
        print("\nEnter a new task (or type 'exit' to quit)")
        task_title: str = input("Enter your task title: ").strip()
        if task_title.lower() == "exit":
            print("Agent stopped.")
            logger.info("Agent stopped.")
            break
        if not task_title:
            print("Task title cannot be empty.")
            logger.info("Task title cannot be empty.")
            continue
        task_description: str = input("Enter your task description: ").strip()
        try:
            run_agent(task_title=task_title, description=task_description)
        except KeyboardInterrupt:
            print("\nTask interrupted by user")
            logger.info("\nTask interrupted by user")
        except Exception as error:
            print(f"Error during task execution '{error}'")
            logger.error(f"Error during task execution '{error}'")
            
        

if __name__ == "__main__":
    try:
        main()
    finally:
        tracer_provider.shutdown()
