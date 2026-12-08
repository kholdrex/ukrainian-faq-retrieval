import argparse


def main() -> None:
    parser = argparse.ArgumentParser(prog="uafaq")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("data", "run", "exploratory", "latency", "report", "supplement", "stability", "latency-expanded"):
        sub.add_parser(name)
    command = parser.parse_args().command
    if command == "data":
        from .data import build
        build()
    elif command == "run":
        from .experiment import run
        run()
    elif command == "exploratory":
        from .exploratory import run
        run()
    elif command == "latency":
        from .latency import measure
        measure()
    elif command == "report":
        from .report import report
        report()
    elif command == "supplement":
        from .supplement import analyse
        analyse()
    elif command == "stability":
        from .stability import run
        run()
    else:
        from .latency_expanded import measure
        measure()
