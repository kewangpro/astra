"""AstraRL training center CLI — ``python -m astrarl.cli <grpo|agrpo|opd>``.

Loads a use-case plugin via :mod:`astra_plugin`, validates hooks, then runs
platform ``run_*`` loops. Mission facades ``os.execv`` into this module.
"""
from __future__ import annotations

import argparse
import os
import sys
from types import SimpleNamespace
from typing import Any, Callable

from astra_plugin import ensure_workspace_on_path, load_use_case, validate_hooks


def _ns_from_args(args: argparse.Namespace) -> SimpleNamespace:
    return SimpleNamespace(**vars(args))


def cmd_grpo(args: argparse.Namespace) -> None:
    from astrarl.train_grpo_routing import run_grpo_routing_train

    plugin = load_use_case(args.use_case)
    hooks = validate_hooks("grpo", plugin.make_hooks("grpo"))
    run_grpo_routing_train(_ns_from_args(args), hooks)


def cmd_agrpo(args: argparse.Namespace) -> None:
    from astrarl.train_grpo_traj import run_grpo_traj_train

    plugin = load_use_case(args.use_case)
    hooks = validate_hooks("agrpo", plugin.make_hooks("agrpo"))
    run_grpo_traj_train(_ns_from_args(args), hooks)


def cmd_opd(args: argparse.Namespace) -> None:
    from astrarl.train_opd import run_opd_train

    plugin = load_use_case(args.use_case)
    hooks = validate_hooks("opd", plugin.make_hooks("opd"))
    run_opd_train(_ns_from_args(args), hooks)


def _resolved_use_case(explicit: str | None) -> str:
    return (explicit or os.environ.get("ASTRA_USE_CASE") or "").strip()


def cmd_grpo_generic(args: argparse.Namespace) -> None:
    from astrarl.train_grpo_generic import run_grpo_generic_train

    if not _resolved_use_case(getattr(args, "use_case", "")):
        from astrarl.rlvr_hooks import make_hooks

        hooks = validate_hooks("grpo_generic", make_hooks())
        run_grpo_generic_train(_ns_from_args(args), hooks)
        return

    plugin = load_use_case(args.use_case)
    make = getattr(plugin, "make_hooks", None)
    if not callable(make):
        raise SystemExit("use-case plugin missing make_hooks")
    try:
        hooks = make("grpo_generic")
    except (KeyError, ValueError):
        hooks = make("grpo")
    hooks = validate_hooks("grpo_generic", hooks)
    run_grpo_generic_train(_ns_from_args(args), hooks)


def cmd_grft_harvest(args: argparse.Namespace) -> None:
    """Live frozen-generator G-RFT harvest (no use-case hooks required)."""
    from astrarl.grft_harvest import run_grft_harvest

    run_grft_harvest(_ns_from_args(args))


_COMMANDS: dict[str, Callable[[argparse.Namespace], None]] = {
    "grpo": cmd_grpo,
    "agrpo": cmd_agrpo,
    "opd": cmd_opd,
    "grpo_generic": cmd_grpo_generic,
    "grft_harvest": cmd_grft_harvest,
}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m astrarl.cli", description="AstraRL train CLI")
    p.add_argument("command", choices=sorted(_COMMANDS), help="Learner subcommand")
    p.add_argument("--use-case", default="", help="Use-case plugin module (or ASTRA_USE_CASE env)")
    p.add_argument(
        "--workspace",
        default=os.environ.get("ASTRA_WORKSPACE") or os.environ.get("ASTRA_FINETUNE_DIR") or "",
        help="Cwd / data workspace (alias: recipe finetune_dir)",
    )
    return p


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("command", nargs="?", default=None)
    pre.add_argument("--use-case", default="")
    pre.add_argument("--workspace", default="")
    pre.add_argument("--finetune-dir", default="", dest="finetune_dir")
    # Platform-owned ruler/smoke flags consumed here so product plugins do not
    # fail with unrecognized arguments when recipes stamp them (Phase 152).
    pre.add_argument("--path-verify", dest="path_verify", action="store_true")
    pre.add_argument("--emit-reward-ladder", dest="emit_reward_ladder", action="store_true")
    pre.add_argument("--report-window-steps", dest="report_window_steps", type=int, default=None)
    known, rest = pre.parse_known_args(argv)

    if not known.command or known.command not in _COMMANDS:
        build_parser().print_help()
        sys.exit(2 if not known.command else 0)

    # Platform-only harvest does not need a product use-case plugin.
    if known.command == "grft_harvest":
        from astrarl.grft_harvest import build_argparser as _grft_parser

        if any(a in ("-h", "--help") for a in rest):
            _grft_parser().print_help()
            sys.exit(0)
        harvest_args = _grft_parser().parse_args(rest)
        harvest_args.use_case = known.use_case
        harvest_args.workspace = known.workspace or known.finetune_dir or ""
        harvest_args.finetune_dir = harvest_args.workspace
        harvest_args.path_verify = bool(known.path_verify)
        harvest_args.emit_reward_ladder = bool(known.emit_reward_ladder)
        harvest_args.report_window_steps = known.report_window_steps
        _COMMANDS[known.command](harvest_args)
        return

    use_case = _resolved_use_case(known.use_case)
    platform_generic = known.command == "grpo_generic" and not use_case

    if any(a in ("-h", "--help") for a in rest):
        workspace = known.workspace or known.finetune_dir or ""
        if workspace:
            ensure_workspace_on_path(workspace)
        if platform_generic:
            from astrarl.rlvr_hooks import build_argparser

            build_argparser().parse_args(rest)
            sys.exit(0)
        try:
            plugin = load_use_case(known.use_case)
            parse = getattr(plugin, "parse_args", None)
            if callable(parse):
                parse(known.command, rest)
        except Exception:
            print(f"usage: python -m astrarl.cli {known.command} [learner flags…]")
            print("(install use-case on PYTHONPATH for full --help; see astra_plugin)")
            sys.exit(0)

    workspace = known.workspace or known.finetune_dir or ""
    if workspace:
        os.chdir(workspace)
        ensure_workspace_on_path(workspace)

    if platform_generic:
        from astrarl.rlvr_hooks import parse_args as _rlvr_parse

        args = _rlvr_parse(rest)
    else:
        plugin = load_use_case(known.use_case)
        parse = getattr(plugin, "parse_args", None)
        if callable(parse):
            args = parse(known.command, rest)
        else:
            args = argparse.Namespace(
                command=known.command,
                use_case=known.use_case,
                workspace=workspace,
                finetune_dir=workspace,
                _rest=rest,
            )
            fill = getattr(plugin, "fill_defaults", None)
            if callable(fill):
                args = fill(known.command, args, rest)

    args.use_case = use_case
    args.workspace = workspace
    if not getattr(args, "finetune_dir", None):
        args.finetune_dir = workspace
    if known.path_verify:
        args.path_verify = True
    elif not hasattr(args, "path_verify"):
        args.path_verify = False
    if known.emit_reward_ladder:
        args.emit_reward_ladder = True
    elif not hasattr(args, "emit_reward_ladder"):
        args.emit_reward_ladder = False
    if known.report_window_steps is not None:
        args.report_window_steps = known.report_window_steps
    elif not hasattr(args, "report_window_steps"):
        args.report_window_steps = None

    _COMMANDS[known.command](args)


if __name__ == "__main__":
    main()
