import asyncio
import concurrent.futures
import datetime
import inspect
import sys


def run_async(coro):
    """Run an async coroutine from synchronous code.

    When called from an async context (an event loop is already running in the
    current thread), the coroutine runs in a dedicated thread with its own loop
    instead of raising "asyncio.run() cannot be called from a running event
    loop". This is needed because MCP tools are async-only while the LangGraph
    graph is synchronous.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        return executor.submit(asyncio.run, coro).result()

class Logger:
    _instance = None

    def __new__(cls, *args, **kwargs):
        """
        Implements the Singleton pattern to ensure only one instance of Logger exists.
        """
        if cls._instance is None:
            cls._instance = super(Logger, cls).__new__(cls)
        return cls._instance

    def __init__(self, name="Global"):
        """
        Initialize the logger instance. 
        Note: Since it's a singleton, this runs only once during the first instantiation.
        """
        if not hasattr(self, 'initialized'):
            self.name = name
            self.initialized = True

    def _log(self, level, message):
        """
        Internal method to extract metadata and format the log entry.
        """
        # Get the current timestamp
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # Use inspect to get the caller's information
        # stack[0] is _log
        # stack[1] is the public method (info/warning/error)
        # stack[2] is the actual line of code that called the public method
        stack = inspect.stack()
        caller_frame_info = stack[2]
        caller_frame = caller_frame_info.frame
        
        func_name = caller_frame_info.function
        line_no = caller_frame_info.lineno
        
        # Attempt to determine the class name
        # If the caller is a method, 'self' will be in the local variables of the caller's frame
        caller_locals = caller_frame.f_locals
        if 'self' in caller_locals:
            class_name = caller_locals['self'].__class__.__name__
        elif 'cls' in caller_locals:
            class_name = caller_locals['cls'].__name__
        else:
            # Fallback for module-level calls
            class_name = "Module"

        # Format: [Time] [Type] [Class.Function:Line] Message
        log_entry = f"[{timestamp}] [{level}] [{class_name}.{func_name}:{line_no}] {message}"
        print(log_entry)

    def info(self, message):
        self._log("INFO", message)

    def warning(self, message):
        self._log("WARNING", message)

    def error(self, message):
        self._log("ERROR", message)

# Module-level instance for global access
logger = Logger()

# --- Sample Usage Script (Equivalent to test_logger.py) ---
# if __name__ == "__main__":
#     # Test 1: Module-level call
#     logger.info("This is a module-level info message.")

#     # Test 2: Inside a class method
#     class DatabaseConnector:
#         def connect(self):
#             logger.info("Connecting to the database...")
#             try:
#                 # Simulate an error
#                 raise ValueError("Connection failed")
#             except Exception as e:
#                 logger.error(f"Failed to connect: {e}")

#     db = DatabaseConnector()
#     db.connect()

#     # Test 3: Inside a standard function
#     def process_data():
#         logger.warning("Processing data... please wait.")

#     process_data()
