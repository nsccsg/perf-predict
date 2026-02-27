# **Contributing**

This details all you need to start
making contributions.

## Prerequisites

- [Make][]
- [Python][Python]
- A Posix/Unix-compliant shell (bash, zsh, sh, etc.)

## Scripts

We use [Make][] to handle everything scripting-wise --
including utility and helper commands. `make help`
whenever you are unsure of what to run.

## Testing

The following will run all tests.

```sh
make test
```

## Creating commits

Commit messages should conform to [Conventional commits][].

We also ask that your code is formatted before committing
by running:

```sh
make lint
make fmt
```

## Submitting a Pull Request

Push your changes to your fork/branch and create a Pull Request
against the main branch. Please include a clear and concise description
of your changes and why they are necessary. Also ensure that your Pull Request
title conforms to [Conventional commits][] and that you have incremented version
numbers in `perfpredict/__version__.py` according to [SemVer][].

## Creating an issue

Please ensure that there is no similar issue already open before
creating a new one. Providing as much information as possible will
make it easier for us.

[Make]: https://www.gnu.org/software/make/#download
[Python]: https://www.python.org
[Conventional commits]: https://www.conventionalcommits.org
[SemVer]: https://semver.org
