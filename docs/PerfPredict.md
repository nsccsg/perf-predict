# Introduction
Domain scientists typically do not have the bandwidth to dig into maximising the performance they can get from high-performance computing systems, resulting in inefficient utilisation of the large-scale resources available to the community.

To this end, this tool aims to help users to know the best amount of resources to use for a calculation. It is currently configured for NSCC Singapore's systems, ASPIRE 2A and ASPIRE 2B. The active machine is detected automatically from the hostname when running on a cluster, and can be selected explicitly with the `--machine` flag (see [Usage](usage.md)).

Currently, the tool works for the following applications:
- [VASP](https://vasp.at/)
- [Quantum ESPRESSO](https://www.quantum-espresso.org/)

PerfPredict also provides MCP (Model Context Protocol) servers, enabling AI agents to automate the resource sizing and job script generation workflow directly within an LLM-powered environment. For setup and usage, see [MCP Server Integration](mcp.md).

## Table of contents
- [Installation instructions](installation.md)
- [Usage](usage.md)
	- [VASP](apps/vasp.md)
	- [Quantum ESPRESSO](apps/qe.md)
- [Site Adaptation](adaptation.md)
- [MCP Server Integration](mcp.md)
- [Contributing](contributing.md)
- [Limitations and wishlist](limitations_wishlist.md)
