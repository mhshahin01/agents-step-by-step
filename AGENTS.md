# AGENTS.md

## Project purpose

This repository teaches agent development through small, runnable examples that progress from foundational concepts to complete agent systems. Optimize for learner understanding, reproducibility, and steady increases in complexity.

## Repository structure

- Keep one UV-managed Python project at the repository root.
- Put each use case in a numbered folder named `NN-use-case`, such as `01-simple-agent`.
- Use this canonical layout for every numbered lesson, including copied or imported external tutorials. Update imported commands and links to match:

  ```text
  NN-use-case/
  ├── use-case-readme.md
  ├── code/
  │   └── N-module.py
  └── tutorials/
      ├── tutorial-name.md
      ├── concept-*.md
      └── interactive/
          └── topic-name/
              └── *.html
  ```

- Give every `NN-use-case` folder a root-level `use-case-readme.md` guide whose name matches the folder slug. Treat it as the user's map: explain the folder's purpose, recommended reading order, every module with its tutorial section and run command, and links to deeper tutorials and interactive diagrams.
- Put all standalone Python modules in `code/`. Keep the main tutorial and other written tutorials directly in `tutorials/`. Prefer descriptive tutorial filenames such as `concept-simple-agent.md`; a lesson entry point may also be named `README.md`.
- Put interactive HTML files in `tutorials/interactive/`. Group related diagrams in a descriptive subfolder such as `agentstate/` or `agent-loop/`, and update tutorial links and each diagram's back link for the extra folder level. A single standalone diagram may live directly in `interactive/`.
- When a lesson contains multiple modules, prefix their filenames with `N-` in story order, using positive integers such as `1-`, `2-`, and `10-` as needed.
- Treat inserted modules and order changes as normal plan evolution. Renumber every affected subsequent module or folder to keep the sequence contiguous, with no gaps or duplicate prefixes. Update filenames, commands, links, tutorial order, the root learning plan, and the current checkpoint together.
- Run lesson modules from the repository root with paths such as `uv run python 01-simple-agent/code/1-simple_agent.py`. Numbered folder names contain hyphens and are script locations, not importable Python packages.
- When writing relative links in a lesson tutorial, use `../code/` for modules and keep tutorial assets relative to `tutorials/`.
- Update the root `README.md` lesson list whenever a lesson is added, removed, or renamed.
- Keep design and implementation records under `docs/` when a task requires them.

## Lesson design

- Teach one main concept per lesson. A new lesson should add a clear capability to earlier concepts.
- Explain what is new compared with the previous lesson instead of repeating every foundational detail.
- Prefer deterministic local tools for foundational lessons. Introduce external APIs only when they are the subject of the lesson.
- Keep modules small enough for a learner to read in one sitting. Split files only when a new responsibility justifies it.
- Use meaningful names, type hints, and tool docstrings that describe arguments. Avoid comments that merely repeat the code.
- Do not introduce abstractions for future lessons before the current lesson needs them.

## Models and dependencies

- Use open-weight models that learners can run locally. Ollama is the default runtime.
- Keep lesson code minimal by default. Add model or CLI configuration only when the lesson teaches it.
- Use LangChain for agent primitives, LangGraph for explicit orchestration, and LangSmith or Langfuse for observability and evaluation when those topics are introduced.
- Observability must remain optional. Core examples must run without tracing credentials.
- Manage Python dependencies with UV in the root `pyproject.toml`. Add a dependency only when a lesson imports it directly or the project metadata needs it.
- Do not require a hosted model provider for a local-first lesson.

## Documentation

- Use the `tutorialize-unifier` skill for each lesson tutorial.
- Cover the learning objective, new concept, execution flow, code walkthrough, exact commands, expected output, experiments, troubleshooting, recap, and official references.
- Keep commands accurate for the current code and include Windows PowerShell examples when environment variables are needed.
- Never use em dashes in documentation, code comments, or other generated content.

## Safety and local configuration

- Never commit credentials, API keys, tokens, or `.env` files.
- When a lesson needs configuration, read it from environment variables or CLI arguments. Do not silently send lesson data to external services.
- Keep generated environments, caches, and local settings out of version control through `.gitignore`.

## Verification

Run verification from the repository root after every change:

1. Run `uv sync` when dependencies change.
2. Compile changed modules with `uv run python -m py_compile <path>`.
3. Exercise deterministic functions with direct Python assertions.
4. Run the lesson's documented command with a tool-capable local model and inspect the result, including tool calls for agent lessons.
5. Check that the root README, lesson README, and this file still describe the actual behavior.

The initial project has no test framework. Do not add testing scaffolding unless it is requested or a later task explicitly establishes that convention. If runtime verification is unavailable, report exactly what was not run.
