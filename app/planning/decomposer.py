from langchain_ollama import ChatOllama
from app.states.task_doer_agent_state import PlanStep, TaskPlan

class TaskDecomposer:
    def __init__(self, model: ChatOllama) -> None:
        self.decomposer_model = model.with_structured_output(TaskPlan)
        
    def task_decomposer(self, title: str, description: str, previus_memoris: str | None) -> TaskPlan:
            prompt = f"""You are an expert Task Decomposition Agent specialized in code generation.
            Your task is to decompose the given programming task into logically ordered, actionable subtasks.

            ### Configuration
            MAX_STEPS = 7

            ### Instructions
            1. Understand the task requirements, inputs, outputs, and constraints.
            2. Break the task into meaningful and logically ordered subtasks.
            3. The number of subtasks MUST NOT exceed MAX_STEPS. Use fewer steps if sufficient.
            4. Identify dependencies between subtasks.
            5. Each subtask must have a clear objective and expected output.
            6. Focus exclusively on generating complete, correct, and error-free code.
            7. Static reasoning about syntax and logical correctness is allowed.

            Return the task decomposition strictly according to the provided TaskPlan schema.
            
            ### Input Task:
            title: {title}
            description: {description}
            """
            
            result = self.decomposer_model.invoke(prompt)
            return result

    def __repr__(self):
        pass
        