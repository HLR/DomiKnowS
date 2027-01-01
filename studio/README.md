# Embodied Agent Studio

Launch a local web IDE for DomiKnowS embodied agents from any directory.
Use standalone Python 3.12+ and either pipx or Node.js with npm.
Leave Conda before starting.

```sh
pipx run embodied-agent-studio
```

Or use npm.

```sh
npx embodied-agent-studio
```

Open [Studio](http://127.0.0.1:8731) once startup completes. Try the cabinet
example on CPU. Stop the server with Ctrl+C. Run the same command next time.

The package includes the frontend, agent examples and runtime sources.
No Git checkout or frontend build is required. The first launch installs
dependencies including PyTorch and can take several minutes. Both launchers
share the catalog, cached runtime and Python environment under
`~/.agent-studio`. Set `STUDIO_HOME` to change this location.
If uv is available it provisions Python 3.12. Otherwise setup uses venv and pip.

Append `--port 8732` to change ports, `--environment PATH` to choose a
virtual environment, `--refresh` to recheck dependencies or `--worker` for
worker mode. Benchmark datasets, simulator installations and GPU drivers
are separate.
