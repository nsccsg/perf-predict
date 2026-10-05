# **Contributing**

This details all you need to start making contributions to PerfPredict.

## Prerequisites

To develop for PerfPredict, you will need:

- [Make][]
- [Python](https://www.python.org) 3.10+
- [uv](https://docs.astral.sh/uv/) (`pip install uv`)
- A Posix/Unix-compliant shell (bash, zsh, sh, etc.)

## Getting Started

We use `uv` for fast, reliable dependency management and environment synchronization.

### Environment Setup

To synchronize your local environment with the project lockfile, run:

```sh
make sync
```

This ensures you have all the necessary dependencies installed in a local virtual environment. You can use `uv run <command>` to execute scripts within this environment without needing to manually activate it.

## Scripts

We use [Make][] to handle task automation. Run `make help` whenever you are unsure of what to run.

### Common Development Commands

| Command | Purpose |
|---------|---------|
| `make sync` | Sync environment with lockfile |
| `make lint` | Run ruff linter with auto-fix |
| `make fmt` | Format code with ruff formatter |
| `make test` | Run pytest suite |
| `make bench` | Run benchmarks |

## Testing

Ensuring the stability of our resource recommendations is critical.

### Running Tests
Run the full test suite:
```sh
make test
```

### Running Benchmarks
We maintain a set of micro-benchmarks for core mathematical kernels to ensure computational efficiency:
```sh
make bench
```

## Creating commits

Commit messages should conform to [Conventional commits][].

We require all code to be linted and formatted before committing. Please run:

```sh
make lint
make fmt
```
These tools are powered by `ruff` to ensure a consistent style across the codebase.

## Submitting a Pull Request

Push your changes to your fork/branch and create a Pull Request against the main branch. Please include a clear and concise description of your changes and why they are necessary. 

### Versioning
Ensure that your Pull Request title conforms to [Conventional commits][] and that you have incremented the version number in `perfpredict/__version__.py` according to [SemVer][]. This file serves as the single source of truth for the project version.

## Contributing Areas

We welcome contributions across the following areas:
- **Application Modules**: Improving input parsing or resource heuristics for VASP, QE, or GROMACS.
- **Model Development**: Improving the regression models and training pipelines.
- **AI Agent Integration**: Enhancing the MCP server and agent logic in `perfpredict/agent/`.
- **Documentation**: Improving the guides in `docs/`.

## Creating an issue

Please ensure that there is no similar issue already open before creating a new one. Providing as much information as possible (e.g., input files, expected vs actual results) will make it easier for us to help.

[Make]: https://www.gnu.org/software/make/#download
[Conventional commits]: https://www.conventionalcommits.org
[SemVer]: https://semver.org
