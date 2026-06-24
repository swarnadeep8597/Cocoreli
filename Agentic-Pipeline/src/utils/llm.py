import re
import json
import time
from openai import OpenAI
import ollama
import structlog
import importlib.util
import sys
from pathlib import Path
from typing import Dict, Any, Tuple

# Import config directly from file
config_path = Path(__file__).resolve().parents[2] / "config.py"
spec = importlib.util.spec_from_file_location("config", config_path)
config = importlib.util.module_from_spec(spec)
spec.loader.exec_module(config)

from .exceptions import InvalidResponse

LOG = structlog.get_logger()

client_gpt = OpenAI(api_key=config.OPENAI["api_key"])
client_llama = OpenAI(
    api_key=config.LLAMA["api_key"], base_url=config.LLAMA["base_url"]
)


def get_prompt(content):
    prompt = ""
    for k, v in content.items():
        prompt += "{}:```{}```\n".format(k, v)
    return prompt


def chat(messages, model, functions=[]) -> Tuple[str, Any, Dict[str, Any]]:
    """
    Chat with the LLM model and track time and token usage.
    
    Returns:
        Tuple containing:
        - response content (str)
        - tool calls (Any)
        - metrics dict with timing and token info (Dict[str, Any])
    """
    metrics = {
        "start_time": time.time(),
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "duration_seconds": 0
    }
    
    if functions:
        tools = None
        if config.FUNCTIONS_AS_TOOLS:
            tools = [
                {"type": "function", "function": function} for function in functions
            ]
        else:
            messages[0]["content"] += "\n**Tools**\n{}".format(json.dumps(functions))

    try:
        if model == "ollama":
            model = config.OLLAMA["model"]
            start_time = time.time()
            response = ollama.chat(model=model, messages=messages, format="json", tools=tools)
            metrics["duration_seconds"] = time.time() - start_time
            
            # Ollama doesn't provide token counts directly
            # Estimate based on characters (rough approximation)
            input_text = "".join([msg.get("content", "") for msg in messages])
            output_text = response["message"]["content"]
            metrics["input_tokens"] = len(input_text) // 4  # Rough estimate
            metrics["output_tokens"] = len(output_text) // 4  # Rough estimate
            metrics["total_tokens"] = metrics["input_tokens"] + metrics["output_tokens"]
            
            return response["message"]["content"], None, metrics

        if model == "OPENAI":
            client = client_gpt
            model = config.OPENAI["model"]
            LOG.info(f"Using OpenAI model: {model}")
            
            # Check if API key is set
            if not config.OPENAI["api_key"]:
                LOG.error("OpenAI API key is not set in config.py")
                metrics["duration_seconds"] = time.time() - metrics["start_time"]
                return json.dumps({"error": "OpenAI API key is not set in config.py"}), None, metrics
        elif model == "CLAUDE":
            # Import Anthropic for Claude
            try:
                import requests
                from anthropic import Anthropic, APIConnectionError, APIError, RateLimitError
                
                # Check if API key is set
                if not config.CLAUDE["api_key"]:
                    LOG.error("Claude API key is not set in config.py")
                    metrics["duration_seconds"] = time.time() - metrics["start_time"]
                    return json.dumps({"error": "Claude API key is not set in config.py"}), None, metrics
                    
                # Initialize Anthropic client
                client_claude = Anthropic(api_key=config.CLAUDE["api_key"])
                
                # Convert messages format if needed for Claude
                claude_messages = []
                system_content = ""
                for msg in messages:
                    if msg["role"] == "system":
                        # Claude handles system messages differently
                        system_content = msg["content"]
                        continue
                    else:
                        claude_messages.append({"role": msg["role"], "content": msg["content"]})
                
                # Use Anthropic's API with retry logic
                LOG.info(f"Using Claude model: {config.CLAUDE['model']}")
                
                max_retries = 3
                retry_delay = 2
                
                for attempt in range(max_retries):
                    try:
                        start_time = time.time()
                        response = client_claude.messages.create(
                            model=config.CLAUDE["model"],
                            max_tokens=4096,
                            temperature=0,
                            system=system_content,
                            messages=claude_messages
                        )
                        metrics["duration_seconds"] = time.time() - start_time
                        
                        # Claude provides token usage in the response
                        if hasattr(response, 'usage'):
                            metrics["input_tokens"] = response.usage.input_tokens
                            metrics["output_tokens"] = response.usage.output_tokens
                            metrics["total_tokens"] = response.usage.input_tokens + response.usage.output_tokens
                        else:
                            # Estimate if not provided
                            input_text = system_content + "".join([msg.get("content", "") for msg in claude_messages])
                            output_text = response.content[0].text
                            metrics["input_tokens"] = len(input_text) // 4
                            metrics["output_tokens"] = len(output_text) // 4
                            metrics["total_tokens"] = metrics["input_tokens"] + metrics["output_tokens"]
                        
                        return response.content[0].text, None, metrics
                    except (APIConnectionError, requests.exceptions.ConnectionError) as e:
                        if attempt < max_retries - 1:
                            LOG.warning(f"Connection error with Claude API (attempt {attempt+1}/{max_retries}): {str(e)}")
                            time.sleep(retry_delay)
                            retry_delay *= 2  # Exponential backoff
                        else:
                            LOG.error(f"Failed to connect to Claude API after {max_retries} attempts: {str(e)}")
                            metrics["duration_seconds"] = time.time() - metrics["start_time"]
                            return json.dumps({"error": f"Connection error with Claude API after {max_retries} attempts. Please check your internet connection and try again.", "status": "error"}), None, metrics
                    except RateLimitError as e:
                        LOG.error(f"Rate limit exceeded with Claude API: {str(e)}")
                        metrics["duration_seconds"] = time.time() - metrics["start_time"]
                        return json.dumps({"error": "Claude API rate limit exceeded. Please try again later.", "status": "error"}), None, metrics
                    except APIError as e:
                        LOG.error(f"Claude API error: {str(e)}")
                        metrics["duration_seconds"] = time.time() - metrics["start_time"]
                        return json.dumps({"error": f"Claude API error: {str(e)}", "status": "error"}), None, metrics
                    except Exception as e:
                        LOG.error(f"Unexpected error with Claude API: {str(e)}")
                        metrics["duration_seconds"] = time.time() - metrics["start_time"]
                        return json.dumps({"error": f"Unexpected error with Claude API: {str(e)}", "status": "error"}), None, metrics
            except ImportError:
                LOG.error("Anthropic package not installed. Install with: pip install anthropic")
                metrics["duration_seconds"] = time.time() - metrics["start_time"]
                return json.dumps({"error": "Anthropic package not installed. Run 'pip install anthropic' to use Claude.", "status": "error"}), None, metrics
        else:
            client = client_llama
            model = config.LLAMA["model"]
            LOG.info(f"Using LLaMA model: {model}")

        # Prepare API call parameters
        api_params = {
            "model": model,
            "messages": messages,
            "response_format": config.OPENAI["response_format"],
            "max_tokens": config.OPENAI["max_tokens"],
            "temperature": config.OPENAI["temperature"],
        }
        
        # Only add tools parameter if it's not None
        if tools is not None:
            api_params["tools"] = tools

        start_time = time.time()
        response = client.chat.completions.create(**api_params)
        metrics["duration_seconds"] = time.time() - start_time
        
        # OpenAI/LLaMA compatible APIs provide token usage in the response
        if hasattr(response, 'usage'):
            metrics["input_tokens"] = response.usage.prompt_tokens
            metrics["output_tokens"] = response.usage.completion_tokens
            metrics["total_tokens"] = response.usage.total_tokens
        
        return response.choices[0].message.content, response.choices[0].message.tool_calls, metrics
    except Exception as e:
        error_msg = f"Error calling LLM API: {str(e)}"
        LOG.error(error_msg)
        metrics["duration_seconds"] = time.time() - metrics["start_time"]
        return json.dumps({"error": error_msg, "status": "error"}), None, metrics

def parse_response(content):
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        json_match = re.search(r"\{.*\}", content, re.DOTALL)
        if json_match:
            json_str = json_match.group()
            def fix_code_field(match):
                start, code, end = match.groups()
                code_single_line = "\\n".join(line for line in code.splitlines())
                return f'{start}{code_single_line}{end}'

            json_str = re.sub(r'("code":\s*")([\s\S]*?)("(?=\s*,\s*"\w+":|\s*\}))', fix_code_field, json_str)

            try:
                return json.loads(json_str)
            except json.JSONDecodeError:
                raise InvalidResponse("Could not parse JSON from response.")
    raise InvalidResponse("Could not parse JSON from response.")
