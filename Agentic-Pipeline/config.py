# make a copy in src/ and fill in the necessary information
OPENAI = {
    "model": "gpt-4.1",
    "api_key": "",
    "response_format": {"type": "json_object"},
    "max_tokens": 16384,
    "temperature": 0,
    "input_cost": 0.00000250,
    "output_cost": 0.00001000,
}

OLLAMA = {"model": "gemma3:latest"}

LLAMA = {
    "model": "meta-llama/Llama-3.3-70B-Instruct-Turbo",
    "api_key": "",
    "base_url": "https://api.aimlapi.com/v1",
}

CLAUDE = {
    "model": "claude-3-5-sonnet-20240620",
    "api_key": "",
    "base_url": "https://api.anthropic.com/v1",
}

PATH = {
    "input": "data/inputs/{0}.json",
    "res_raw": "data/outputs/{0}_{1}_{2}_{3}.txt",
    "res_json": "data/outputs/{0}_{1}_{2}_{3}.json",
    "res_call": "data/outputs/{0}_{1}_{2}_{3}_call.txt",
    "prompt": "data/outputs/{0}_{1}_{2}_{3}_prompt.json",
    "functions": "src/functions/{0}.py",
    "actions": "data/outputs/{0}_{1}_{2}.json",
}

FUNCTIONS_AS_TOOLS = False
