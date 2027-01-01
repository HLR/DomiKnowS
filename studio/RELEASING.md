# Releasing Studio

Set the version in `studio/package.json` for both registries. Build from
a clean, reviewed checkout with Python 3.12+, uv, npm and Node 24.
The build reads the working copies of tracked runtime sources. Review the
wheel and tarball before publishing.

```sh
python studio/release.py
```

The wheel and npm tarball appear in `studio/dist`. Copy either file to a
machine without the repository. For version 1.0.0, run one of these commands
from the download directory.

```sh
pipx run --spec ./embodied_agent_studio-1.0.0-py3-none-any.whl embodied-agent-studio
npx --yes --package ./embodied-agent-studio-1.0.0.tgz embodied-agent-studio
```

Check the cabinet example, the source list and a CPU training job.

The manual **Package Embodied Agent Studio** workflow builds both packages
without publishing by default. Configure the GitHub environment
`studio-release` with `STUDIO_PYPI_TOKEN` and `STUDIO_NPM_TOKEN` for the
registries you intend to use. Enable the corresponding publish inputs when
dispatching the workflow for the reviewed revision. Each registry requires
permission to publish the unscoped name `embodied-agent-studio`.
