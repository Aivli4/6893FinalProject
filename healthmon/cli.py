import argparse
from .research.commands import add_commands

def main():
    parser = argparse.ArgumentParser(description="HealthMon | Patient Understanding")
    add_commands(parser.add_subparsers(required=True))
    args = parser.parse_args()
    args.research_command(args)
