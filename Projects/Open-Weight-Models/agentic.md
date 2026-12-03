# Agentic, Tool-Use & Function-Calling Open-Weight Models

Autonomous AI agents require models that do more than generate coherent prose; they must plan, reason over environment states, select APIs from a registry, emit structured JSON payloads without syntax errors, and handle multi-turn tool feedback loops. This guide breaks down the premier open-weight models engineered for tool use, function calling, and agentic workflows.

---

## 1. Master Agentic & Tool-Use Comparison Matrix

| Model Identifier | Developer | Total Params | Active Params | BF16 Size | GGUF Q4_K_M | BFCL v3 Overall Score | Tool Calling Architecture | Primary Strength |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`Qwen2.5-72B-Instruct`** | Alibaba Cloud | 72.7B | 72.7B | ~145 GB | ~44.5 GB | **88.6%** | Native `<tool_call>` Special Tokens | Complex parallel function calling, error recovery |
| **`Qwen2.5-Coder-32B-Instruct`** | Alibaba Cloud | 32.5B | 32.5B | ~65 GB | ~19.8 GB | **87.9%** | Native `<tool_call>` Tokens | Multi-file code refactoring, Bash command execution |
| **`Llama-3.3-70B-Instruct`** | Meta AI | 70.6B | 70.6B | ~141 GB | ~43.2 GB | **88.2%** | `<|start_header_id|>ipython` special header | Zero-shot tool selection, long context multi-turn loops |
| **`Llama-3.1-8B-Instruct`** | Meta AI | 8.03B | 8.03B | ~16.1 GB | ~4.9 GB | **78.4%** | Native Special Headers | Fast local agents; low memory footprint |
| **`functionary-small-v3.1`** | MeetKai | 8.0B (Llama-3.1 base) | 8.0B | ~16.0 GB | ~4.9 GB | **84.3%** | TypeScript Definition Prompting | Zero hallucinated JSON schemas, exact parameter typing |
| **`functionary-medium-v3.1`** | MeetKai | 70.6B (Llama-3.3 base) | 70.6B | ~141 GB | ~43.2 GB | **89.5%** | TypeScript Definition Prompting | Parallel tool execution, complex nested schemas |
| **`Command-R-Plus (104B)`** | Cohere | 104B | 104B | ~208 GB | ~63.0 GB | **85.1%** | Native Multi-Step Tool Pipeline | Grounded RAG with exact citation spans and tool chaining |
| **`Command-R (35B)`** | Cohere | 35B | 35B | ~70 GB | ~21.5 GB | **81.7%** | Native Tool Pipeline | Enterprise RAG agents, connector-based tool orchestration |
| **`gorilla-openfunctions-v2`** | UC Berkeley | 7.0B | 7.0B | ~14.0 GB | ~4.3 GB | **82.5%** | Specialized AST Output Parser | Large API registries (searching 1,000+ APIs), REST calls |
| **`Mistral-Large-2 (123B)`** | Mistral AI | 123B | 123B | ~246 GB | ~75.0 GB | **87.4%** | Constrained Grammar & Tool Tokens | Multi-turn planning, strict JSON compliance |

---

## 2. In-Depth Architectural Profiles

### 1. Alibaba Qwen 2.5 (32B & 72B) & Qwen 2.5-Coder
* **Berkeley Function Calling Benchmark (BFCL) Leader:** Qwen 2.5 models consistently achieve top rankings among open-weight models on BFCL, rivaling proprietary models like GPT-4o and Claude 3.5 Sonnet.
* **Specialized Token Format:**
  * Ingests tools in standard JSON schema definitions under `<tools>...</tools>`.
  * Outputs function calls using dedicated tokens:
    ```xml
    <tool_call>
    {"name": "fetch_financial_metrics", "arguments": {"ticker": "AAPL", "year": 2024}}
    </tool_call>
    ```
* **Parallel Execution:** Emits multiple consecutive `<tool_call>` blocks in a single generation step when independent queries are requested (e.g., retrieving stock prices for five different companies simultaneously).

### 2. Meta Llama 3.3 & 3.1 Instruct
* **Native IPython & Custom Tool Special Headers:**
  * Uses `<|start_header_id|>ipython<|end_header_id|>` to invoke code interpreter tools or external functions.
  * Treats tool execution results as an environment turn: `<|start_header_id|>ipython<|end_header_id|>\n{"result": 42}<|eot_id|>`.
* **Zero-Shot Generalization:** Generalizes to novel tool schemas with zero few-shot examples required in the system prompt.

### 3. MeetKai Functionary v3 & v3.1
* **The Problem with Raw JSON Schema:** Standard LLMs often fail when parsing massive, repetitive JSON schemas, generating syntax errors or hallucinating keys.
* **TypeScript Representation:** Functionary converts tool schemas into concise **TypeScript interface definitions** inside the context window. LLMs understand TypeScript syntax with higher spatial efficiency and fewer tokens than verbose JSON schemas:
  ```typescript
  // Tool definition given to Functionary
  namespace functions {
    type execute_sql_query = (_: {
      query: string,
      timeout_seconds?: number
    }) => any;
  }
  ```
* **Streaming Function Calls:** Generates function calls as structured streams, allowing client backends to validate parameters on the fly before generation finishes.

### 4. Cohere Command R & Command R+
* **Grounded RAG with Citations:** When an agent queries external documents, Command R automatically correlates output assertions with specific citation spans in the retrieved chunks (`[1]`, `[2]`), making agent reasoning auditable and verifiable.
* **Multi-Step Tool Chaining:** Designed specifically for iterative loops: Step 1 Call Tool $\to$ Step 2 Analyze Result $\to$ Step 3 Call Dependent Tool $\to$ Step 4 Synthesize Final Answer.

### 5. Production Agent Guardrails: Constrained Decoding, MCP & Sandboxing
1. **Constrained / Grammar-Guided Decoding (`XGrammar` / `Outlines` / `GBNF`):** Even the best 70B models occasionally emit trailing commas or invalid JSON keys. In `vLLM` / `SGLang` / `llama-server`, pass `response_format={"type": "json_schema", "json_schema": ...}` to mask invalid vocabulary logits at every decode step—guaranteeing **100% schema-valid JSON** with $< 1\text{ ms}$ overhead!
2. **Model Context Protocol (MCP):** Standardizes how open-weight agents discover and invoke external tools, databases, and repositories over JSON-RPC (`stdio` / `SSE`), decoupling tool registries from model-specific prompt templates.
3. **Sandboxed Code Execution:** Never `exec()` model-generated Python or Bash on the host! Route tool execution into ephemeral **Docker / gVisor / Firecracker (E2B)** containers with `--network=none`, read-only rootfs, and strict memory/CPU timeouts.

---

## 3. How to Run Open-Weight Agentic Models

### Recipe A: Function Calling with `llama-server` (OpenAI-Compatible Tools API)

`llama-server` natively translates tool calls into OpenAI-compatible tool response formats:

```bash
# Start server with Llama-3.3-70B or Qwen2.5-Coder-32B
llama-server \
  -hf bartowski/Qwen2.5-Coder-32B-Instruct-GGUF:Q4_K_M \
  --port 8000 \
  -ngl 99 \
  -c 16384
```

Query the server using the official OpenAI Python SDK:

```python
from openai import OpenAI
import json

client = OpenAI(base_url="http://localhost:8000/v1", api_key="not-needed")

tools = [
    {
        "type": "function",
        "function": {
            "name": "query_database",
            "description": "Execute a read-only SQL query against the metrics database",
            "parameters": {
                "type": "object",
                "properties": {
                    "sql": {"type": "string", "description": "The SELECT query to run"}
                },
                "required": ["sql"]
            }
        }
    }
]

response = client.chat.completions.create(
    model="qwen2.5-coder",
    messages=[
        {"role": "user", "content": "What was our highest latency endpoint yesterday?"}
    ],
    tools=tools,
    tool_choice="auto"
)

message = response.choices[0].message
if message.tool_calls:
    for tool_call in message.tool_calls:
        print(f"Tool to invoke: {tool_call.function.name}")
        args = json.loads(tool_call.function.arguments)
        print(f"Arguments: {args}")
```

---

### Recipe B: Complete Autonomous Agent ReAct Loop in Python

A standalone execution loop where an open-weight model acts as an agent, executes Python functions, and iterates until the goal is solved:

```python
import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "Qwen/Qwen2.5-7B-Instruct"
device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")

tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map=device)

# 1. Define Tool Implementation
def calculate_compound_interest(principal: float, rate: float, years: int) -> float:
    return principal * ((1 + rate) ** years)

TOOL_REGISTRY = {
    "calculate_compound_interest": calculate_compound_interest
}

TOOLS_SCHEMA = [
    {
        "name": "calculate_compound_interest",
        "description": "Calculates compound interest for investment returns.",
        "parameters": {
            "type": "object",
            "properties": {
                "principal": {"type": "number", "description": "Initial capital"},
                "rate": {"type": "number", "description": "Annual interest rate as decimal (e.g. 0.08 for 8%)"},
                "years": {"type": "integer", "description": "Number of years"}
            },
            "required": ["principal", "rate", "years"]
        }
    }
]

# 2. Agent Execution Loop
messages = [
    {
        "role": "system",
        "content": f"You are a helpful financial agent. You have access to tools:\n{json.dumps(TOOLS_SCHEMA, indent=2)}\nTo call a tool, respond with: <tool_call>{{\"name\": \"tool_name\", \"arguments\": {{...}}}}</tool_call>"
    },
    {"role": "user", "content": "If I invest $25,000 at 7.5% annual return for 12 years, what will my balance be?"}
]

for turn in range(5):
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    
    output_ids = model.generate(**inputs, max_new_tokens=256)
    response_text = tokenizer.decode(output_ids[0][inputs.input_ids.shape[1]:], skip_special_tokens=False)
    
    messages.append({"role": "assistant", "content": response_text})
    
    # Check for tool call
    if "<tool_call>" in response_text:
        call_raw = response_text.split("<tool_call>")[1].split("</tool_call>")[0].strip()
        call_obj = json.loads(call_raw)
        tool_name = call_obj["name"]
        args = call_obj["arguments"]
        
        print(f"Agent requested tool: {tool_name} with {args}")
        tool_fn = TOOL_REGISTRY[tool_name]
        result = tool_fn(**args)
        
        # Feed observation back to agent
        observation_msg = f"<tool_response>{{\"result\": {result}}}</tool_response>"
        messages.append({"role": "user", "content": observation_msg})
    else:
        # Final answer reached
        print("\nAgent Final Answer:\n", response_text.replace("<|im_end|>", "").strip())
        break
```
