# Step 8 — Developer notes

## Summary

This step contains practical development workflow, tests, and tips for extending
and packaging the GambitNN project. It focuses on Python tooling used by the
repository.

## Previous

`docs/play.md` (Step 7)

## Next

`docs/examples.md` (Step 9) — runnable snippets and quick tests.

## Developer Workflow

1. **Setting Up the Environment**

   Ensure you have the following installed:

   - [Python](https://www.python.org/) (>= 3.8)
   - [pip](https://pip.pypa.io/en/stable/) (>= 21.0)
   - [virtualenv](https://virtualenv.pypa.io/en/stable/) (optional, but recommended)

   Then, clone the repository and install dependencies:

   ```bash
   git clone <repo-url>
   cd <repo-directory>
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Running Tests**

   To run the tests, use:

   ```bash
   pytest -q
   ```

   This will execute the test suite and report any failures.

3. **Repository Layout**

   - `gambitnn/` — main package
     - `env/` — board wrapper
     - `mcts/` — PUCT implementation
     - `net/` — model and move encoding
     - `utils/` — helper utilities (torch utils, etc.)
   - `scripts/` — play and train scripts
   - `tests/` — unit tests
   - `docs/` — project documentation (this guide)

4. **Extending the Network**

   - Replace `PolicyValueNet` in `gambitnn/net/model.py` with a deeper or
     residual architecture for stronger performance. Keep the input shape
     (13,8,8) and policy output size (`POLICY_SIZE`) unless you update move
     encoding and other consumers.

5. **Adding a Replay Buffer**

   - For stable training, implement a replay buffer that stores many self-play
     games. Sample minibatches from the buffer rather than training on individual
     new games only. This reduces variance and stabilizes learning.

6. **Packaging and Editable Install**

   - For development it's convenient to install the package in editable mode so
     local imports work without sys.path hacks:

   ```bash
   pip install -e .
   ```

   - Alternatively, the scripts include a small `sys.path` insertion to import the
     local package when running `python scripts/*.py` from repo root.

7. **Performance and Scaling**

   - This repository is intentionally single-threaded and educative. For larger
     training runs consider:
     - multiple self-play worker processes that write to a shared replay buffer,
     - a trainer process that consumes the buffer and updates the model,
     - checkpointing and resume support, and
     - moving compute to GPU for neural net forward/backward.

8. **Contributing**

   - Keep changes small and add tests for new behaviors.
   - Document new public functions and modules in `docs/`.
   - Use feature branches and clear commit messages.

## Troubleshooting

- If you encounter issues, check the [FAQ](docs/faq.md) or [GitHub issues](https://github.com/issues) for solutions.
- For environment-related problems, ensure all dependencies are correctly installed and the environment variables are set.
- `ModuleNotFoundError: No module named 'gambitnn'`: either run scripts from
  the repo root (scripts already add repo root to sys.path) or use an editable
  install (`pip install -e .`).
- Tkinter missing on macOS: install Python from python.org or ensure your
  Python build is linked to Tcl/Tk. On Homebrew installations you may need to
  install `tcl-tk` and reinstall Python linked against it.

## Acknowledgments

Thanks to all contributors and maintainers for their hard work and dedication. Your efforts are greatly appreciated!

---

Previous: `docs/play.md` (Step 7)

Next: `docs/examples.md` (Step 9) — runnable snippets and quick tests.
