"""ncp — NVIDIA Claude Proxy CLI.

Primary usage:

    ncp                         # start proxy + launch claude
    ncp proxy                   # start proxy only (no claude)
    ncp models list             # show configured model aliases
    ncp models show ALIAS       # detail for one alias
    ncp config                  # show resolved settings
    ncp test [PROMPT]           # send a live test message to the proxy
    ncp status                  # check whether a proxy is running on the port
    ncp init                    # interactively create a .env file
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
import webbrowser
from pathlib import Path

import httpx
import typer
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from .._version import __version__

app = typer.Typer(
    name="ncp",
    help="NVIDIA Claude Proxy — run Claude Code on NVIDIA NIM.",
    add_completion=False,
    rich_markup_mode="rich",
    no_args_is_help=True,
)
models_app = typer.Typer(help="Manage model aliases.", add_completion=False)
app.add_typer(models_app, name="models")

console = Console()
err_console = Console(stderr=True)

_DEFAULT_CLAUDE_CODE_MAX_OUTPUT_TOKENS = 65536


# ── helpers ────────────────────────────────────────────────────────────────────


def _base_url(host: str, port: int) -> str:
    return f"http://{host}:{port}"


def _health_url(host: str, port: int) -> str:
    return f"{_base_url(host, port)}/healthz"


def _wait_for_proxy(
    host: str, port: int, timeout: float = 20.0, required_version: str | None = None
) -> bool:
    """Poll /healthz until the proxy is accepting connections.

    If `required_version` is set, also verify the proxy's version matches.
    """
    url = _health_url(host, port)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            r = httpx.get(url, timeout=2.0)
            if r.status_code == 200:
                if required_version:
                    data = r.json()
                    if data.get("version") != required_version:
                        # Version mismatch — don't reuse.
                        return False
                return True
        except Exception:  # noqa: BLE001
            pass
        time.sleep(0.3)
    return False


def _load_settings():
    """Return settings, prompting for NVIDIA_API_KEY if it is missing."""
    from ..config.settings import Settings

    # Fast path — everything already configured.
    try:
        s = Settings()  # type: ignore[call-arg]
        # Propagate into os.environ so child proxy subprocess inherits it.
        os.environ["NVIDIA_API_KEY"] = s.nvidia_api_key
        return s
    except Exception:
        pass

    # Key is missing — prompt the user and offer to save it.
    console.print(
        Panel(
            "Get a [bold]free[/bold] key (no credit card) at [cyan]https://build.nvidia.com[/cyan]",
            title="[yellow]NVIDIA_API_KEY not set[/yellow]",
            border_style="yellow",
        )
    )
    api_key = typer.prompt("NVIDIA_API_KEY (paste here)", hide_input=False).strip()
    if not api_key:
        err_console.print("[red]No API key provided. Aborting.[/red]")
        raise typer.Exit(1)

    os.environ["NVIDIA_API_KEY"] = api_key

    save = typer.confirm(
        "Save key to ~/.config/nvd-claude-proxy/.env for future runs?",
        default=True,
    )
    if save:
        _save_api_key(api_key)

    try:
        s = Settings()  # type: ignore[call-arg]
        # Ensure all key settings are visible to child processes.
        os.environ["NVIDIA_API_KEY"] = s.nvidia_api_key
        return s
    except Exception as exc:
        err_console.print(f"[red]Configuration error:[/red] {exc}")
        raise typer.Exit(1) from exc


def _save_api_key(api_key: str) -> None:
    env_path = Path.home() / ".config" / "nvd-claude-proxy" / ".env"
    env_path.parent.mkdir(parents=True, exist_ok=True)
    # Merge with existing file if present.
    lines: list[str] = []
    if env_path.exists():
        lines = [
            line
            for line in env_path.read_text().splitlines()
            if not line.startswith("NVIDIA_API_KEY=")
        ]
    lines.insert(0, f"NVIDIA_API_KEY={api_key}")
    env_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    console.print(f"[green]✓[/green] Key saved to [dim]{env_path}[/dim]")


def _load_registry(settings=None):
    import warnings

    from ..config.models import load_model_registry

    path = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return load_model_registry(path)


def _startup_banner(host: str, port: int, registry) -> None:
    base = _base_url(host, port)

    # Model table
    tbl = Table(box=box.SIMPLE, show_header=False, padding=(0, 1))
    tbl.add_column("alias", style="cyan")
    tbl.add_column("→", style="dim")
    tbl.add_column("nim_id", style="white")
    tbl.add_column("caps", style="dim")

    for alias, spec in list(registry.specs.items())[:8]:
        caps = []
        if spec.supports_tools:
            caps.append("tools")
        if spec.supports_vision:
            caps.append("vision")
        if spec.supports_reasoning:
            caps.append("think")
        tbl.add_row(alias, "→", spec.nvidia_id, " ".join(caps))

    # Export hint
    hint = (
        f"[dim]export[/dim] ANTHROPIC_BASE_URL={base}\n"
        f"[dim]export[/dim] ANTHROPIC_API_KEY=not-used\n"
        f"[dim]export[/dim] ANTHROPIC_MODEL={registry.default_big}"
    )

    console.print()
    console.print(
        Panel.fit(
            tbl,
            title=f"[bold green]nvd-claude-proxy[/bold green] [dim]v{__version__}[/dim]",
            subtitle=f"[green]{base}[/green]",
            border_style="green",
        )
    )
    console.print(Panel(hint, title="[dim]Shell exports[/dim]", border_style="dim"))
    console.print()


def _resolve_claude_code_max_output_tokens(primary_model_max_output: int) -> str:
    """Choose Claude Code's client-side output ceiling.

    The proxy can still clamp upstream `max_tokens` per provider capability, but
    Claude Code has its own response-size guard controlled by
    `CLAUDE_CODE_MAX_OUTPUT_TOKENS`. Setting that guard to a provider's 16k
    `max_output` caused long agent/browser turns to fail client-side with:

        Claude's response exceeded the 16384 output token maximum

    Keep Claude Code's guard comfortably above common long-turn output, while
    honoring an explicit NCP override and any larger parent-shell value.
    """
    override = os.environ.get("NCP_CLAUDE_CODE_MAX_OUTPUT_TOKENS")
    if override:
        try:
            return str(max(primary_model_max_output, int(override)))
        except ValueError:
            err_console.print(
                "[yellow]⚠[/yellow] Ignoring invalid NCP_CLAUDE_CODE_MAX_OUTPUT_TOKENS "
                f"value: {override!r}"
            )

    inherited = os.environ.get("CLAUDE_CODE_MAX_OUTPUT_TOKENS")
    inherited_int = 0
    if inherited:
        try:
            inherited_int = int(inherited)
        except ValueError:
            err_console.print(
                "[yellow]⚠[/yellow] Ignoring invalid CLAUDE_CODE_MAX_OUTPUT_TOKENS "
                f"value: {inherited!r}"
            )

    return str(
        max(
            primary_model_max_output,
            inherited_int,
            _DEFAULT_CLAUDE_CODE_MAX_OUTPUT_TOKENS,
        )
    )


# ── ncp  (default: start proxy + claude) ──────────────────────────────────────


@app.callback()
def _root(ctx: typer.Context) -> None:
    """NVIDIA Claude Proxy — run Claude Code on NVIDIA NIM."""


@app.command()
def code(
    model: str = typer.Option(
        None,
        "--model",
        "-m",
        help="Claude model alias to pass as ANTHROPIC_MODEL.",
    ),
    port: int = typer.Option(None, "--port", "-p", help="Proxy port (overrides PROXY_PORT)."),
    host: str = typer.Option(None, "--host", help="Bind host (overrides PROXY_HOST)."),
    no_claude: bool = typer.Option(
        False, "--no-claude", help="Start proxy only, don't launch claude."
    ),
    claude_args: str = typer.Option(
        "",
        "--claude-args",
        help='Extra args passed to claude, e.g. "--dangerously-skip-permissions".',
    ),
    api_key: str = typer.Option(
        None, "--api-key", "-k", help="NVIDIA API key (nvapi-…). Overrides NVIDIA_API_KEY env var."
    ),
    update_claude: bool = typer.Option(
        False, "--update-claude", help="Run npm update on claude-code before launching."
    ),
    bare: bool = typer.Option(
        False,
        "--bare/--full-claude",
        help=(
            "Launch Claude Code in --bare API-key mode. Use --full-claude to load "
            "normal Claude Code plugins/hooks/MCP discovery (default: --full-claude)."
        ),
    ),
) -> None:
    """Start the proxy then launch [bold]claude[/bold] automatically.

    Installs [cyan]@anthropic-ai/claude-code[/cyan] via npm if not present.
    Pass [cyan]--update-claude[/cyan] to also pull the latest version.
    """
    if api_key:
        os.environ["NVIDIA_API_KEY"] = api_key
    settings = _load_settings()
    effective_host = host or settings.proxy_host
    effective_port = port or settings.proxy_port
    registry = _load_registry(settings)
    effective_model = model or registry.default_big

    _run_proxy_and_claude(
        settings=settings,
        host=effective_host,
        port=effective_port,
        model=effective_model,
        launch_claude=not no_claude,
        claude_extra_args=claude_args.split() if claude_args.strip() else [],
        update_claude=update_claude,
        bare=bare,
    )


def _run_proxy_and_claude(
    *,
    settings,
    host: str,
    port: int,
    model: str,
    launch_claude: bool,
    claude_extra_args: list[str],
    update_claude: bool = False,
    bare: bool = False,
) -> None:
    registry = _load_registry(settings)

    # ── reuse existing proxy if already healthy ─────────────────────────────
    # Check if a proxy is already running on the port.
    is_up = _wait_for_proxy(host, port, timeout=1.0)
    reused = False
    if is_up:
        # Check if the version matches.
        matches = _wait_for_proxy(host, port, timeout=0.5, required_version=__version__)
        if matches:
            console.print(f"[dim]Reusing proxy already running on {_base_url(host, port)}[/dim]")
            proxy_proc = None

            def _stop_proxy():
                pass  # not ours to stop
            reused = True
        else:
            # Stale proxy detected. If PROXY_AUTO_KILL=1 is set, kill it automatically.
            if os.environ.get("PROXY_AUTO_KILL") == "1":
                bind_preflight_check(host, port)
            else:
                err_console.print(f"[yellow]⚠ Stale proxy detected on port {port}.[/yellow]")
                err_console.print(f"  Current version: [bold]{__version__}[/bold]")
                err_console.print(
                    "  Run [cyan]ncp kill[/cyan] to stop the old instance, then try again."
                )
                raise typer.Exit(1)

    if not reused:
        # Port is not responding, or stale proxy was just killed.
        # Check if port is in use and handle according to PROXY_AUTO_KILL.
        bind_preflight_check(host, port)

        # ── start the proxy as a subprocess ───────────────────────────────────
        env = os.environ.copy()
        env["PROXY_HOST"] = host
        env["PROXY_PORT"] = str(port)

        import tempfile

        log_file = tempfile.NamedTemporaryFile(delete=False, prefix="ncp-proxy-", suffix=".log")
        log_path = Path(log_file.name)

        proxy_proc = subprocess.Popen(
            [sys.executable, "-m", "nvd_claude_proxy.main"],
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )

        def _stop_proxy():
            if proxy_proc and proxy_proc.poll() is None:
                proxy_proc.terminate()
                try:
                    proxy_proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proxy_proc.kill()
            if log_path.exists():
                try:
                    log_path.unlink()
                except Exception:
                    pass

        # ── wait for readiness ─────────────────────────────────────────────────
        with console.status("[bold green]Starting proxy…[/bold green]"):
            ready = _wait_for_proxy(host, port, timeout=20.0)

        if not ready:
            err_console.print("[red]Proxy did not start in time.[/red]")
            if log_path.exists():
                logs = log_path.read_text().splitlines()[-10:]
                if logs:
                    err_console.print("[dim]Last 10 lines of proxy log:[/dim]")
                    for line in logs:
                        err_console.print(f"  {line}")
            _stop_proxy()
            raise typer.Exit(1)

    _startup_banner(host, port, registry)

    if not launch_claude:
        console.print("[green]Proxy running.[/green]  Press [bold]Ctrl+C[/bold] to stop.\n")
        try:
            if proxy_proc:
                proxy_proc.wait()
            else:
                signal.pause()  # wait indefinitely if we reused an existing proxy
        except (KeyboardInterrupt, AttributeError):
            console.print("\n[dim]Stopping proxy…[/dim]")
        finally:
            _stop_proxy()
        return

    # ── launch claude ──────────────────────────────────────────────────────────
    claude_bin = _ensure_claude(update=update_claude)
    if claude_bin is None:
        err_console.print(
            "[red]✗[/red] Could not install [bold]claude[/bold]. "
            "Please install Node.js (https://nodejs.org) then re-run [cyan]ncp code[/cyan].\n"
            "The proxy is running — connect any Anthropic-compatible client."
        )
        console.print("[green]Proxy running.[/green]  Press [bold]Ctrl+C[/bold] to stop.\n")
        try:
            if proxy_proc:
                proxy_proc.wait()
            else:
                signal.pause()
        except KeyboardInterrupt:
            pass
        finally:
            _stop_proxy()
        return

    claude_env = os.environ.copy()
    claude_env["ANTHROPIC_BASE_URL"] = _base_url(host, port)
    # Force API-key mode for Claude Code. The proxy validates PROXY_API_KEY if
    # configured, otherwise it ignores the key value. Do not inherit a stale
    # Anthropic/OAuth key from the parent shell: interactive Claude Code may
    # otherwise prefer keychain/OAuth state and show "Not logged in" even though
    # the local proxy is configured correctly.
    claude_env["ANTHROPIC_API_KEY"] = settings.proxy_api_key or "not-used"
    claude_env["ANTHROPIC_MODEL"] = model
    claude_env["ANTHROPIC_SMALL_FAST_MODEL"] = registry.default_small
    # Claude Code v2 uses these default-model names in the model picker and in
    # interactive mode with custom ANTHROPIC_BASE_URL gateways.
    claude_env["ANTHROPIC_DEFAULT_OPUS_MODEL_NAME"] = model
    claude_env["ANTHROPIC_DEFAULT_SONNET_MODEL_NAME"] = "claude-sonnet-4-6"
    claude_env["ANTHROPIC_DEFAULT_HAIKU_MODEL_NAME"] = registry.default_small
    # Set Claude Code's client-side output ceiling above the provider's usual
    # 16k cap so long agent/browser turns don't fail inside Claude Code before
    # the proxy/model can finish cleanly.
    primary_spec = registry.resolve(model)
    claude_env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] = _resolve_claude_code_max_output_tokens(
        primary_spec.max_output
    )

    claude_cmd = [claude_bin]
    if bare and "--bare" not in claude_extra_args:
        claude_cmd.append("--bare")
    if "--model" not in claude_extra_args and "-m" not in claude_extra_args:
        claude_cmd.extend(["--model", model])
    claude_cmd.extend(claude_extra_args)
    console.print(f"[dim]Launching:[/dim] [cyan]{' '.join(claude_cmd)}[/cyan]\n")

    result = None
    try:
        result = subprocess.run(claude_cmd, env=claude_env)
    except KeyboardInterrupt:
        pass
    finally:
        console.print("\n[dim]Stopping proxy…[/dim]")
        _stop_proxy()

    raise typer.Exit(getattr(result, "returncode", 0) if result is not None else 0)


def _ensure_claude(*, update: bool = False) -> str | None:
    """Return the path to the `claude` binary, installing or updating it if needed.

    Installation strategy:
      1. If `claude` is already in PATH and `update` is False → return immediately.
      2. If `update` is True and npm is available → run ``npm update -g @anthropic-ai/claude-code``.
      3. If `claude` is not in PATH and npm is available → run ``npm install -g @anthropic-ai/claude-code``.
      4. If npm is not available → print instructions and return None.
    """
    import shutil

    claude = shutil.which("claude")
    npm = shutil.which("npm")

    if claude and not update:
        return claude

    if npm is None:
        if claude is None:
            err_console.print(
                "[yellow]⚠[/yellow]  [bold]npm[/bold] not found. "
                "Install Node.js from [cyan]https://nodejs.org[/cyan] then re-run [cyan]ncp code[/cyan]."
            )
        return claude  # may still be non-None (installed but update skipped)

    if claude is None:
        console.print(
            "[dim]claude not found — installing [bold]@anthropic-ai/claude-code[/bold] via npm …[/dim]"
        )
        action = "install"
    else:
        console.print("[dim]Checking for [bold]@anthropic-ai/claude-code[/bold] updates …[/dim]")
        action = "install"  # npm install -g always upgrades to latest

    try:
        result = subprocess.run(
            [npm, "install", "-g", "@anthropic-ai/claude-code"],
            capture_output=True,
            text=True,
            timeout=120,
        )
        if result.returncode == 0:
            new_path = shutil.which("claude")
            if new_path:
                console.print(
                    f"[green]✓[/green] claude installed/updated at [cyan]{new_path}[/cyan]"
                )
                return new_path
            # PATH may not include npm global bin yet — try common locations
            for candidate in _npm_global_bin_candidates():
                probe = candidate / "claude"
                if probe.exists():
                    console.print(f"[green]✓[/green] claude installed at [cyan]{probe}[/cyan]")
                    return str(probe)
            err_console.print(
                "[yellow]⚠[/yellow]  npm install succeeded but `claude` still not in PATH. "
                "Add npm global bin to your PATH, then run [cyan]ncp code[/cyan] again."
            )
            return None
        else:
            err_console.print(f"[red]✗[/red]  npm {action} failed:\n{result.stderr.strip()}")
            return claude  # return existing if we had one
    except subprocess.TimeoutExpired:
        err_console.print("[red]✗[/red]  npm timed out after 120 s.")
        return claude
    except Exception as exc:  # noqa: BLE001
        err_console.print(f"[red]✗[/red]  npm error: {exc}")
        return claude


def _npm_global_bin_candidates() -> list[Path]:
    """Common npm global bin directories that might not be in PATH."""
    home = Path.home()
    candidates = [
        home / ".npm-global" / "bin",
        home / ".local" / "bin",
        Path("/usr/local/bin"),
        Path("/usr/local/lib/node_modules/.bin"),
    ]
    # macOS homebrew node
    for prefix in ["/opt/homebrew", "/usr/local/opt/node"]:
        candidates.append(Path(prefix) / "bin")
    # nvm
    nvm_dir = os.environ.get("NVM_DIR") or str(home / ".nvm")
    nvm_current = Path(nvm_dir) / "versions" / "node"
    if nvm_current.is_dir():
        for node_ver in sorted(nvm_current.iterdir(), reverse=True):
            candidates.append(node_ver / "bin")
            break  # only latest
    return candidates


# ── ncp proxy ─────────────────────────────────────────────────────────────────


@app.command()
def proxy(
    port: int = typer.Option(None, "--port", "-p"),
    host: str = typer.Option(None, "--host"),
    api_key: str = typer.Option(
        None, "--api-key", "-k", help="NVIDIA API key (nvapi-…). Overrides NVIDIA_API_KEY env var."
    ),
) -> None:
    """Start the proxy server only (no [bold]claude[/bold])."""
    if api_key:
        os.environ["NVIDIA_API_KEY"] = api_key
    settings = _load_settings()
    effective_host = host or settings.proxy_host
    effective_port = port or settings.proxy_port
    _run_proxy_and_claude(
        settings=settings,
        host=effective_host,
        port=effective_port,
        model="",
        launch_claude=False,
        claude_extra_args=[],
    )


# ── ncp status ────────────────────────────────────────────────────────────────


@app.command()
def status(
    port: int = typer.Option(None, "--port", "-p"),
    host: str = typer.Option(None, "--host"),
) -> None:
    """Check whether the proxy is running and print model info."""
    settings = _load_settings()
    effective_host = host or settings.proxy_host
    effective_port = port or settings.proxy_port
    base = _base_url(effective_host, effective_port)

    try:
        r = httpx.get(f"{base}/healthz", timeout=3.0)
        if r.status_code == 200:
            console.print(f"[green]● Proxy is UP[/green]  {base}")
            # Also hit /v1/models
            mr = httpx.get(f"{base}/v1/models", timeout=3.0)
            if mr.status_code == 200:
                models = mr.json().get("data", [])
                console.print(f"  Models served: {', '.join(m['id'] for m in models[:5])}")
        else:
            console.print(f"[yellow]● Unexpected status {r.status_code}[/yellow]  {base}")
    except Exception:
        console.print(f"[red]● Proxy is DOWN[/red]  {base}")
        console.print("  Run [cyan]ncp proxy[/cyan] or [cyan]ncp[/cyan] to start it.")
        raise typer.Exit(1)


# ── ncp models list ───────────────────────────────────────────────────────────


@models_app.command("list")
def models_list() -> None:
    """List all configured model aliases."""
    settings = _load_settings()
    registry = _load_registry(settings)

    tbl = Table(
        title="Model aliases",
        box=box.ROUNDED,
        show_lines=False,
        header_style="bold cyan",
    )
    tbl.add_column("Alias", style="cyan", no_wrap=True)
    tbl.add_column("NVIDIA NIM id", style="white")
    tbl.add_column("Tools", justify="center")
    tbl.add_column("Vision", justify="center")
    tbl.add_column("Reasoning", justify="center")
    tbl.add_column("Failover →", style="dim")

    for alias, spec in registry.specs.items():
        marker = lambda v: "[green]✓[/green]" if v else "[dim]–[/dim]"
        default_tag = ""
        if alias == registry.default_big:
            default_tag = " [dim](big)[/dim]"
        elif alias == registry.default_small:
            default_tag = " [dim](small)[/dim]"
        tbl.add_row(
            alias + default_tag,
            spec.nvidia_id,
            marker(spec.supports_tools),
            marker(spec.supports_vision),
            marker(spec.supports_reasoning),
            ", ".join(spec.failover_to) or "–",
        )

    console.print(tbl)


# ── ncp models show ───────────────────────────────────────────────────────────


@models_app.command("show")
def models_show(alias: str = typer.Argument(..., help="Model alias to inspect.")) -> None:
    """Show full configuration for a single model alias."""
    settings = _load_settings()
    registry = _load_registry(settings)

    spec = registry.specs.get(alias)
    if spec is None:
        # Try prefix fallback
        resolved = registry.resolve(alias)
        console.print(
            f"[yellow]'{alias}' not found directly; resolved to '{resolved.alias}'[/yellow]"
        )
        spec = resolved

    rows = [
        ("Alias", spec.alias),
        ("NVIDIA NIM id", spec.nvidia_id),
        ("Supports tools", str(spec.supports_tools)),
        ("Supports vision", str(spec.supports_vision)),
        ("Supports reasoning", str(spec.supports_reasoning)),
        ("Reasoning style", spec.reasoning_style),
        ("Max context tokens", f"{spec.max_context:,}"),
        ("Max output tokens", f"{spec.max_output:,}"),
        (
            "Temperature override",
            str(spec.temperature_override) if spec.temperature_override else "–",
        ),
        ("Failover chain", ", ".join(spec.failover_to) if spec.failover_to else "–"),
    ]

    tbl = Table(box=box.SIMPLE, show_header=False, padding=(0, 1))
    tbl.add_column("field", style="dim")
    tbl.add_column("value", style="white")
    for k, v in rows:
        tbl.add_row(k, v)

    console.print(Panel(tbl, title=f"[bold cyan]{spec.alias}[/bold cyan]", border_style="cyan"))


# ── ncp config ────────────────────────────────────────────────────────────────


@app.command()
def config() -> None:
    """Show resolved proxy configuration (API key is masked)."""
    settings = _load_settings()

    tbl = Table(box=box.SIMPLE, show_header=False, padding=(0, 1))
    tbl.add_column("var", style="dim")
    tbl.add_column("value", style="white")

    api_key = settings.nvidia_api_key
    masked = api_key[:8] + "…" + api_key[-4:] if len(api_key) > 12 else "***"

    rows = [
        ("NVIDIA_API_KEY", masked),
        ("NVIDIA_BASE_URL", settings.nvidia_base_url),
        ("PROXY_HOST", settings.proxy_host),
        ("PROXY_PORT", str(settings.proxy_port)),
        ("PROXY_API_KEY", "set" if settings.proxy_api_key else "unset"),
        ("LOG_LEVEL", settings.log_level),
        ("MODEL_CONFIG_PATH", settings.model_config_path),
        ("REQUEST_TIMEOUT_SECONDS", str(settings.request_timeout_seconds)),
        ("MAX_RETRIES", str(settings.max_retries)),
        (
            "RATE_LIMIT_RPM",
            str(settings.rate_limit_rpm) + (" (disabled)" if settings.rate_limit_rpm == 0 else ""),
        ),
        (
            "MAX_REQUEST_BODY_MB",
            str(settings.max_request_body_mb)
            + (" (disabled)" if settings.max_request_body_mb == 0 else ""),
        ),
    ]
    for k, v in rows:
        tbl.add_row(k, v)

    console.print(Panel(tbl, title="[bold]nvd-claude-proxy config[/bold]", border_style="dim"))


# ── ncp test ──────────────────────────────────────────────────────────────────


@app.command()
def test(
    prompt: str = typer.Argument("Say 'proxy OK' in exactly 3 words."),
    model: str = typer.Option(None, "--model", "-m"),
    port: int = typer.Option(None, "--port", "-p"),
    host: str = typer.Option(None, "--host"),
) -> None:
    """Send a test message to the running proxy and print the response."""
    settings = _load_settings()
    effective_host = host or settings.proxy_host
    effective_port = port or settings.proxy_port
    base = _base_url(effective_host, effective_port)

    registry = _load_registry(settings)
    effective_model = model or registry.default_big

    payload = {
        "model": effective_model,
        "max_tokens": 64,
        "messages": [{"role": "user", "content": prompt}],
    }

    headers = {"content-type": "application/json"}
    if settings.proxy_api_key:
        headers["x-api-key"] = settings.proxy_api_key

    console.print(f"[dim]POST {base}/v1/messages  model={effective_model}[/dim]")
    try:
        with console.status("Waiting for response…"):
            r = httpx.post(
                f"{base}/v1/messages",
                json=payload,
                headers=headers,
                timeout=30.0,
            )
    except httpx.ConnectError:
        err_console.print(f"[red]Cannot connect to {base}[/red] — is the proxy running?")
        raise typer.Exit(1)

    if r.status_code != 200:
        err_console.print(f"[red]HTTP {r.status_code}[/red]")
        console.print_json(r.text)
        raise typer.Exit(1)

    body = r.json()
    text = ""
    for block in body.get("content", []):
        if block.get("type") == "text":
            text = block["text"]
            break

    usage = body.get("usage", {})
    console.print(
        Panel(
            text or "[dim](no text content)[/dim]",
            title=f"[green]✓ HTTP 200[/green]  stop=[bold]{body.get('stop_reason', '?')}[/bold]"
            f"  in={usage.get('input_tokens', '?')} out={usage.get('output_tokens', '?')}",
            border_style="green",
        )
    )


# ── ncp init ──────────────────────────────────────────────────────────────────


@app.command()
def init(
    force: bool = typer.Option(False, "--force", "-f", help="Overwrite existing .env."),
) -> None:
    """Interactively create a [bold].env[/bold] file in the current directory."""
    # Prefer cwd/.env for local/dev use; fall back to global XDG location.
    local_env = Path(".env")
    global_env = Path.home() / ".config" / "nvd-claude-proxy" / ".env"
    env_path = local_env if local_env.exists() else global_env

    if env_path.exists() and not force:
        overwrite = typer.confirm(f"{env_path} already exists. Overwrite?", default=False)
        if not overwrite:
            console.print("[yellow]Aborted.[/yellow]")
            raise typer.Exit()

    console.print(
        Panel(
            "Get a [bold]free[/bold] NVIDIA API key at [cyan]https://build.nvidia.com[/cyan]\n"
            "(no credit card required)",
            title="NVIDIA API key",
            border_style="cyan",
        )
    )
    api_key = typer.prompt("NVIDIA_API_KEY (paste here)", hide_input=False).strip()

    port = typer.prompt("Proxy port", default="8788")
    host = typer.prompt("Bind host (127.0.0.1 = local only, 0.0.0.0 = all)", default="127.0.0.1")
    proxy_key = typer.prompt("Proxy API key (leave blank = no auth)", default="", hide_input=True)
    log_level = typer.prompt("Log level", default="INFO")

    lines = [
        f"NVIDIA_API_KEY={api_key}",
        f"PROXY_PORT={port}",
        f"PROXY_HOST={host}",
        f"LOG_LEVEL={log_level}",
    ]
    if proxy_key.strip():
        lines.append(f"PROXY_API_KEY={proxy_key}")

    env_path.parent.mkdir(parents=True, exist_ok=True)
    env_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    console.print(f"\n[green]✓[/green] Written [bold]{env_path}[/bold]")
    console.print(
        "\nStart the proxy:\n"
        "  [cyan]ncp[/cyan]                  # start proxy + claude\n"
        "  [cyan]ncp proxy[/cyan]            # proxy only\n"
        "  [cyan]ncp dashboard[/cyan]        # open UI\n"
        "  [cyan]ncp models list[/cyan]      # show model aliases\n"
    )


# ── ncp dashboard ─────────────────────────────────────────────────────────────


@app.command()
def dashboard(
    port: int = typer.Option(None, "--port", "-p", help="Proxy port."),
    host: str = typer.Option(None, "--host", help="Bind host."),
) -> None:
    """Open the management dashboard in your default web browser."""
    # Settings might not be initialized if they just installed
    try:
        settings = _load_settings()
        effective_host = host or settings.proxy_host
        effective_port = port or settings.proxy_port
    except Exception:  # noqa: BLE001
        effective_host = host or "127.0.0.1"
        effective_port = port or 8788

    url = f"http://{effective_host}:{effective_port}/dashboard/"

    # Check if proxy is running
    is_up = _wait_for_proxy(effective_host, effective_port, timeout=0.5)
    if not is_up:
        console.print(
            Panel(
                f"[yellow]Proxy is not currently running on {effective_host}:{effective_port}[/yellow]\n"
                "Launch it with [bold cyan]ncp[/bold cyan] to see live data.",
                title="Dashboard",
                border_style="yellow",
            )
        )

    console.print(f"Opening [cyan]{url}[/cyan] ...")
    webbrowser.open(url)


def bind_preflight_check(host: str, port: int) -> None:
    """Pre-flight check to see if the port is already in use.

    If in use, either kills it automatically (if PROXY_AUTO_KILL=1) or prints
    an abort message and exits.
    """
    import socket

    # We try to bind to check if port is in use
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind((host, port))
            return  # Port is free, we're good!
        except OSError:
            pass  # Port is in use

    # Port is in use. Try to find the PID(s).
    pids: list[str] = []
    try:
        # Run lsof to get the PID(s) using the port
        result = subprocess.run(
            ["lsof", "-ti", f"tcp:{port}"],
            capture_output=True,
            text=True,
            check=False,
        )
        pids = [p.strip() for p in result.stdout.splitlines() if p.strip()]
    except Exception:  # noqa: BLE001
        pass

    # Exclude our own PID
    my_pid = str(os.getpid())
    pids = [pid for pid in pids if pid != my_pid]

    pid_str = pids[0] if pids else "unknown"

    # Check if PROXY_AUTO_KILL is set to "1"
    auto_kill = os.environ.get("PROXY_AUTO_KILL") == "1"

    # Get the command name used to run
    cmd_name = "ncp"
    if sys.argv and sys.argv[0]:
        base_name = os.path.basename(sys.argv[0])
        if "nim" in base_name:
            cmd_name = "nim"

    if auto_kill and pids:
        # Gracefully stop using the same logic as our `kill` command
        for pid in pids:
            try:
                iid = int(pid)
                os.kill(iid, signal.SIGTERM)
                # Wait up to 3 seconds for the port to be freed
                deadline = time.monotonic() + 3.0
                while time.monotonic() < deadline:
                    time.sleep(0.1)
                    try:
                        os.kill(iid, 0)  # raises ProcessLookupError if dead
                    except ProcessLookupError:
                        break
                else:
                    os.kill(iid, signal.SIGKILL)
            except Exception:  # noqa: BLE001
                pass

        # Double check if the port is now free
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind((host, port))
                return  # Port is free now, proceed!
            except OSError:
                pass

    # Port is occupied and we can't/didn't free it. Abort.
    print(f"\n[bind-preflight] port {port} is already in use (PID {pid_str}).")
    print("  Set PROXY_AUTO_KILL=1 to free it automatically, or run:")
    print(f"  {cmd_name} kill --port {port}")
    print("Aborting before uvicorn raises [Errno 98].\n")
    sys.exit(1)


# ── ncp kill ──────────────────────────────────────────────────────────────────


def _proxy_cmdline(pid: str) -> str:
    """Return the command line of *pid* as a single string, or '' on error."""
    try:
        import subprocess as _sp

        r = _sp.run(
            ["ps", "-p", pid, "-o", "args="],
            capture_output=True,
            text=True,
        )
        return r.stdout.strip()
    except Exception:
        return ""


def _is_proxy_process(pid: str) -> bool:
    """Return True only when the process looks like the nvd_claude_proxy server.

    Uses the process argv so we never accidentally target Claude Code, the
    shell, or any other tool that happens to share the port momentarily.
    """
    cmdline = _proxy_cmdline(pid)
    return "nvd_claude_proxy" in cmdline or ("main.py" in cmdline and "nvd" in cmdline)


@app.command()
def kill(
    port: int = typer.Option(None, "--port", "-p"),
    host: str = typer.Option(None, "--host"),
) -> None:
    """Kill the proxy process listening on the proxy port.

    Only targets processes whose command line contains 'nvd_claude_proxy',
    so Claude Code and other tools are never affected.
    Uses SIGTERM first (graceful), then SIGKILL after 3 s if still alive.
    """
    import signal as _signal
    import time as _time

    settings = _load_settings()
    effective_port = port or settings.proxy_port

    try:
        import subprocess as _sp

        # Port-only lookup — avoids any name-based pattern that could match claude.
        result = _sp.run(
            ["lsof", "-ti", f"tcp:{effective_port}"],
            capture_output=True,
            text=True,
        )
        port_pids = {p.strip() for p in result.stdout.splitlines() if p.strip()}

        # Filter: keep only confirmed proxy processes; never kill ourselves.
        my_pid = str(os.getpid())
        pids = {pid for pid in port_pids if pid != my_pid and _is_proxy_process(pid)}

        if not pids:
            console.print(f"[dim]No nvd_claude_proxy process found on port {effective_port}.[/dim]")
            return

        for pid in sorted(pids, key=int, reverse=True):
            iid = int(pid)
            try:
                # Graceful shutdown first.
                os.kill(iid, _signal.SIGTERM)
                console.print(f"[dim]SIGTERM → PID {pid} …[/dim]")
                deadline = _time.monotonic() + 3.0
                while _time.monotonic() < deadline:
                    _time.sleep(0.1)
                    try:
                        os.kill(iid, 0)  # probe — raises if already gone
                    except ProcessLookupError:
                        break
                else:
                    # Still alive after 3 s — force kill.
                    os.kill(iid, _signal.SIGKILL)
                    console.print(f"[yellow]SIGKILL → PID {pid}[/yellow]")
                console.print(f"[green]✓[/green] Stopped proxy PID {pid}")
            except ProcessLookupError:
                pass  # already gone
            except Exception as e:
                err_console.print(f"[dim]Failed to stop {pid}: {e}[/dim]")
    except FileNotFoundError:
        err_console.print("[yellow]lsof not found — cannot auto-kill. Run:[/yellow]")
        err_console.print(f"  kill $(lsof -ti tcp:{effective_port})")


# ── version ───────────────────────────────────────────────────────────────────


@app.command()
def version() -> None:
    """Print version and exit."""
    console.print(f"nvd-claude-proxy [cyan]{__version__}[/cyan]")


# ── entry point ───────────────────────────────────────────────────────────────


def main() -> None:
    app()


if __name__ == "__main__":
    main()
