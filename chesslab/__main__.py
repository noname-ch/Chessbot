"""Command line entry point.

  chesslab                    start the web app (http://127.0.0.1:8642)
  chesslab serve --port 9000
  chesslab list               list all bots
  chesslab uci <bot-id>       run a bot as a UCI engine
"""
import argparse
import webbrowser
import threading


def main():
    ap = argparse.ArgumentParser(prog="chesslab", description="ChessBot Lab - train, test and battle chess bots")
    sub = ap.add_subparsers(dest="cmd")
    s = sub.add_parser("serve", help="start the web app (default)")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8642)
    s.add_argument("--open", action="store_true", help="open the browser")
    sub.add_parser("list", help="list bots")
    u = sub.add_parser("uci", help="run a bot as a UCI engine")
    u.add_argument("bot_id")
    args = ap.parse_args()

    from .paths import ensure_dirs
    ensure_dirs()
    if args.cmd == "list":
        from . import bots
        for spec in bots.list_specs():
            elo = spec.get("anchor_elo") or spec.get("est_elo") or (spec.get("elo_test") or {}).get("elo") or ""
            print(f"{spec['id']:32} {spec['kind']:8} {str(elo):6} {spec['name']}")
    elif args.cmd == "uci":
        from . import uci
        uci.run(args.bot_id)
    else:
        from . import server
        host = getattr(args, "host", "127.0.0.1")
        port = getattr(args, "port", 8642)
        if getattr(args, "open", False):
            threading.Timer(1.0, lambda: webbrowser.open(f"http://{host}:{port}")).start()
        server.run(host, port)


if __name__ == "__main__":
    main()
