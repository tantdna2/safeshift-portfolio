"""Khởi chạy hoặc xuất ảnh chụp giao diện kiểm toán SafeShift CT3-M2."""

import argparse
from pathlib import Path
import sys
import webbrowser

from safeshift.evaluation import ct3_audit as audit
from safeshift.evaluation import ct3_ui as ui
from safeshift.evaluation.ct3_ui_server import CT3UIServer, LOOPBACK


def _parse(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("serve", "export-bundle"):
        args = commands.add_parser(command)
        args.add_argument("--preset", choices=ui.PRESETS, default="v11")
        args.add_argument("--readonly", action="store_true")
        if command == "serve":
            args.add_argument("--port", type=int, choices=range(0, 65536), metavar="0..65535",
                              default=8765)
            args.add_argument("--open-browser", action="store_true")
        else:
            args.add_argument("--output", type=Path)
            args.add_argument("--output-dir", type=Path)
            args.add_argument("--emit-halt-html", action="store_true")
    result = parser.parse_args(argv or ["serve"])
    if result.command == "export-bundle" and result.output is None and result.output_dir is None:
        parser.error("export-bundle yêu cầu --output hoặc --output-dir")
    return result


def _session(args, mode):
    return ui.CT3UISession(preset=args.preset, readonly=args.readonly, runtime_mode=mode)


def _serve(args):
    session = _session(args, ui.LIVE)
    with CT3UIServer(session, LOOPBACK, args.port) as server:
        model = session.state()
        url = "http://" + server.authority + "/"
        mode = model.get("data_mode", model["status"])
        print(f"SafeShift CT3-M2 · {mode} · {url}", flush=True)
        if session.session_directory is not None:
            print(f"Thư mục phiên: {session.session_directory}", flush=True)
        if args.open_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


def _export(args):
    session = _session(args, ui.OFFLINE)
    try:
        model = session.verify()
    except audit.AuditError as error:
        if args.emit_halt_html:
            ui.export_bundle(ui.build_halt_viewmodel(error),
                             output=args.output, output_dir=args.output_dir)
        raise
    ui.export_bundle(model, output=args.output, output_dir=args.output_dir)


def main(argv=None):
    args = _parse(sys.argv[1:] if argv is None else argv)
    try:
        (_serve if args.command == "serve" else _export)(args)
    except (audit.AuditError, OSError, RuntimeError) as error:
        if not isinstance(error, audit.AuditError):
            error = audit.AuditError("LOCAL_IO_ERROR")
        failure = ui.build_halt_viewmodel(error, ui.LIVE if args.command == "serve" else ui.OFFLINE)
        sys.stderr.buffer.write(audit.canonical_bytes({**failure, "code": error.code}) + b"\n")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
