# MCP Server Integration

PerfPredict implements the [Model Context Protocol (MCP)](https://modelcontextprotocol.io), allowing AI agents (such as Claude Desktop or Claude Code) to directly utilize PerfPredict's resource prediction and job script generation capabilities. 

PerfPredict can be exposed as an MCP (Model Context Protocol) server,
allowing AI agents such as Claude Code to:

- Inspect VASP input files
- Inspect Quantum ESPRESSO input files
- Recommend CPU/GPU resources
- Generate PBS job scripts
- Validate input datasets before submission

Typical workflow:

1. User generates a VASP/QE input.
2. Agent calls PerfPredict.
3. PerfPredict recommends resources.
4. Agent generates a PBS job script.
5. User reviews and submits.

```
QE/VASP Input
      |
      v
PerfPredict MCP Server
      |
      v
Resource Recommendation
      |
      v
PBS Script Generation
      |
      v
qsub
```

By exposing these functionalities as tools, AI agents can automate the entire workflow from analyzing input files to validating the final PBS job script.

## Installation

To use the MCP servers, you need to install PerfPredict with the `agent` optional dependency group.

### Using `uv`
```bash
uv sync --extra agent
```

### Using `pip`
```bash
pip install "perf-predict[agent]"
```

## Configuration

PerfPredict provides two separate MCP servers to keep the toolset focused:

1.  **`perfpredict-agent-mcp`**: Core prediction and analysis tools.
2.  **`nscc-scheduler-mcp`**: Job script generation and scheduler-specific tools.

### Claude Code Configuration
You can add these servers to your Claude Code session using the `/mcp` command or by adding them to your project's `.claude/settings.json` by running the following commands.

```
claude mcp add --transport stdio perfpredict -- \
  uv --directory /path/to/perf-predict run perfpredict-agent-mcp
claude mcp add --transport stdio nscc-scheduler -- \
  uv --directory /path/to/perf-predict run nscc-scheduler-mcp
```

## Sample Prompts
VASP:
```
Generate a PBS script for the VASP input in ./example/vasp/1_grir443.
Use project ID 12001234.
Use the resources recommended by PerfPredict.
Walltime should be 4 hours.
```

Quantum ESPRESSO:
```
I have a QE input in ./example/qe/1_grir443

Use PerfPredict to validate and recommend resources.
Then use the NSCC scheduler tool to generate a PBS script.

Project ID: 12001234
Walltime: 04:00:00
Output script: ./example/qe/1_grir443/job.pbs
Use CPU first, then GPU.
Do not submit the job.
```
## Server Tool Reference

### 1. PerfPredict MCP Server (`perfpredict-mcp`)
This server focuses on analyzing inputs and predicting the optimal resource configuration.

| Tool | Description | Key Arguments |
| :--- | :--- | :--- |
| `validate_supported_input` | Checks if a VASP or QE input directory can be parsed. | `app` (vasp/qe), `input_path` |
| `predict_resources` | Predicts the recommended CPU/GPU resources. | `app`, `input_path`, `mode`, `machine` |
| `explain_recommendation` | Converts a raw recommendation object into a user-friendly explanation. | `recommendation` (JSON object) |

### 2. NSCC Scheduler MCP Server (`nscc-scheduler-mcp`)
This server handles the translation of predictions into executable PBS scripts for the NSCC scheduler.

| Tool | Description | Key Arguments |
| :--- | :--- | :--- |
| `list_machine_profiles` | Lists available machine configuration profiles. | None |
| `render_pbs_script` | Generates a PBS job script file from a recommendation. | `recommendation`, `project_id`, `output_path` |
| `validate_job_script` | Performs sanity checks on a generated PBS script. | `script_path` |

## Sample AI Agent Workflow

An AI agent can now perform the following sequence of actions to assist a user:

1.  **Validation**: Call `validate_supported_input` to ensure the provided directory contains valid input files.
2.  **Prediction**: Call `predict_resources` to get the optimal resource sizing.
3.  **Explanation**: Use `explain_recommendation` to tell the user *why* these resources were recommended.
4.  **Environment Check**: Call `list_machine_profiles` to identify the correct machine profile for the user's target system.
5.  **Script Generation**: Use `render_pbs_script` to generate a ready-to-submit `.pbs` file.
6.  **Verification**: Run `validate_job_script` to ensure the resulting script is well-formed before presenting it to the user.
