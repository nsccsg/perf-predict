import argparse
from perfpredict.__version__ import __version__


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )

    parser.add_argument(
        "-V", "--version", action="version", version="%%(prog)s %s" % __version__
    )

    # mode: quick or model
    parser.add_argument(
        "--mode",
        dest="mode",
        help="""(required) Prediction mode ('quick' or 'model')
            quick: Heuristics-based recommendations
            model: Regression model-based recommendations
                        """,
    )

    # application: vasp, foam, ...
    parser.add_argument(
        "--app",
        dest="app",
        required=True,
        help="(required) Application name (e.g. vasp, qe, openfoam)",
    )

    # input path
    parser.add_argument(
        "--input",
        dest="input",
        type=str,
        default="./",
        help="Input file or directory (default: ./)",
    )

    # Performance profile.
    parser.add_argument(
        "--profile",
        dest="profile",
        type=str,
        default="balanced",
        help="""Performance profile (default: balanced)
            economy: 0.5x of recommended resources
            balanced: 1.0x of recommended resources
            speed: 2x of recommended resources""",
    )

    # Decide whether to print job script to file.
    parser.add_argument(
        "--print-job-script",
        dest="print_job_script",
        action="store_true",
        help="Print job script. (default: False)",
    )

    # project ID
    parser.add_argument(
        "-P",
        dest="project_id",
        type=str,
        default="<projectID>",
        help="Project ID (default: <projectID>)",
    )

    # read environment setup from a file.
    parser.add_argument(
        "--env-file", dest="env_file", type=str, help="File name for environment setup."
    )

    # machine profile override
    parser.add_argument(
        "--machine",
        dest="machine",
        type=str,
        default=None,
        help=(
            "Override the auto-detected HPC machine profile "
            "(e.g. asp2a). Unknown names are rejected."
        ),
    )

    # debug flag.
    parser.add_argument(
        "--debug",
        dest="debug",
        action="store_true",
        help="Output additional statements for debugging purposes. (default: False)",
    )

    return parser.parse_args()
