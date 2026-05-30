from langchain_ollama import OllamaLLM
from langchain.tools import tool
from langchain_classic.agents import AgentExecutor, create_react_agent
from langchain_core.prompts import PromptTemplate
from langchain_classic.memory import ConversationBufferMemory

# Step 1: Load the local model via Ollama
# OllamaLLM (text completion) is used here because phi3 does not support
# the Ollama tools API. The ReAct pattern is implemented via prompt engineering.
llm = OllamaLLM(model="phi3")

# Step 2: Define a simple tool -- a calculator
@tool
def calculator(expression: str) -> str:
    """Evaluates a basic math expression. Input should be a valid Python math expression."""
    try:
        result = eval(expression)
        return str(result)
    except Exception as e:
        return f"Error: {str(e)}"

# Step 3: Bundle tools together
tools = [calculator]

# Step 4: Define the standard ReAct prompt template inline
# (equivalent to hub.pull("hwchase17/react") — no network call needed)
REACT_TEMPLATE = """You are a helpful AI assistant.

Previous conversation:
{chat_history}

You have access to the following tools:

{tools}

Use the following format:

Question: the question
Thought: think about it
Action: one of [{tool_names}]
Action Input: input to tool
Observation: tool result
Thought: I now know the answer
Final Answer: final answer

Question: {input}
Thought:{agent_scratchpad}"""

memory = ConversationBufferMemory(
    memory_key="chat_history",
    return_messages=False
)
prompt = PromptTemplate.from_template(REACT_TEMPLATE)


# Step 5: Create the ReAct agent
agent = create_react_agent(llm=llm, tools=tools, prompt=prompt)

# Step 6: Wrap in an executor to handle the agent loop
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True,memory=memory , handle_parsing_errors=True)

# Step 7: Run the agent
while True:
    user_input = input("\nYou: ")

    if user_input.lower() in ["exit", "quit"]:
        break

    response = agent_executor.invoke({
        "input": user_input
    })

    print("\nAI:", response["output"])