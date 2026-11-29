# smolagents

smolagents is a minimal agent library from Hugging Face with a small codebase.
Its CodeAgent writes Python code as actions instead of emitting JSON tool calls.
Tools are plain functions wrapped with a decorator, and can be shared on the Hub.
It favours a few hundred lines of readable code over a large framework.
