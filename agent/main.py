"""Run a single reviewed question through the same service as the web UI."""
import argparse
import json

from agent.service import AgentService


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", required=True)
    parser.add_argument("--public", action="store_true", help="确认仅提交公开且已审核的问题")
    args = parser.parse_args()
    for event in AgentService().stream(args.query, public_only=args.public):
        print(json.dumps(event, ensure_ascii=False), flush=True)
        if event["type"] == "error":
            raise SystemExit(1)


if __name__ == "__main__":
    main()
