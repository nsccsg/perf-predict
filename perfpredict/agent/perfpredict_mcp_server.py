from __future__ import annotations

from typing import Any

from mcp.server.fastmcp import FastMCP

from perfpredict.agent.api import predict_resources as predict_resources_api

mcp = FastMCP("PerfPredict MCP", json_response=True)


@mcp.tool()
def validate_supported_input(app: str, input_path: str) -> dict[str, Any]:
    """
    Validate whether PerfPredict can parse the provided VASP or QE input.
    """
    try:
        rec = predict_resources_api(
            app=app,
            input_path=input_path,
            mode="quick",
            machine="aspire2a",
        )
    except Exception as err:
        return {
            "ok": False,
            "error": str(err),
        }

    return {
        "ok": True,
        "app": app,
        "input_path": input_path,
        "metadata": rec.metadata,
        "warnings": rec.warnings,
    }


@mcp.tool()
def predict_resources(
    app: str,
    input_path: str,
    mode: str = "quick",
    machine: str = "aspire2a",
) -> dict[str, Any]:
    """
    Predict CPU/GPU resources for a VASP or Quantum ESPRESSO input.

    This tool does not generate job scripts and does not submit jobs.
    """
    rec = predict_resources_api(
        app=app,
        input_path=input_path,
        mode=mode,
        machine=machine,
    )

    return rec.to_dict()


@mcp.tool()
def explain_recommendation(recommendation: dict[str, Any]) -> str:
    """
    Explain a PerfPredict resource recommendation in user-friendly language.
    """
    resources = recommendation.get("resources", recommendation)

    cpu_nodes = resources.get("cpu_nodes")
    cpu_cores = resources.get("cpu_cores")
    gpu_cards = resources.get("gpu_cards")
    walltime_hours = recommendation.get(
        "walltime_hours", resources.get("walltime_hours")
    )

    parts = []

    if cpu_nodes:
        parts.append(f"PerfPredict recommends {cpu_nodes} CPU node(s).")

    if cpu_cores:
        parts.append(f"PerfPredict recommends {cpu_cores} CPU core(s).")

    if gpu_cards:
        parts.append(f"PerfPredict recommends {gpu_cards} GPU card(s).")

    if walltime_hours:
        parts.append(
            f"Estimated walltime is {walltime_hours} hour(s); "
            "this can be overridden if you expect a longer run."
        )

    if not parts:
        return "PerfPredict did not return a concrete resource recommendation."

    return " ".join(parts)


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
