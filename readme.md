# Content Assistant Agent

This project contains a simple AI agent that takes a topic and turns it into a complete content workflow.

It generates:

- blog post ideas
- a draft article
- formatted Markdown content

The agent uses Google Gemini through a small multi-step pipeline composed of three parts:

- IdeaAgent creates topic ideas
- WriterAgent writes the draft
- FormatterAgent formats the final output

The implementation lives in agent.py.
