"""External AI Agent skill & MCP discovery + one-click installation routes."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException

from moltskin import browser_cli

router = APIRouter()


@router.get("/api/v1/agent-skills")
def get_agent_skills():
    return {"data": browser_cli.detect_agent_skills()}


@router.post("/api/v1/agent-skills/install")
def install_agent_skills(payload: dict[str, Any] | None = None):
    body = payload or {}
    raw_targets = body.get("targets")
    targets: list[str] | None = None
    if isinstance(raw_targets, list):
        targets = [str(t).strip().lower() for t in raw_targets if str(t).strip()]
    install_mcp = bool(body.get("install_mcp", False))
    toolset = str(body.get("toolset") or "core").strip().lower()
    try:
        res = browser_cli.install_skills(targets=targets, install_bin=True)
        mcp_res = None
        if install_mcp:
            mcp_res = browser_cli.install_mcp_configs(targets=targets, toolset=toolset)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(
            422, detail={"code": "AGENT_SKILL_INSTALL_ERROR", "message": str(exc)}
        ) from exc
    out: dict[str, Any] = {**browser_cli.detect_agent_skills(), "result": res}
    if mcp_res is not None:
        out["mcp_result"] = mcp_res
    return {"data": out}


@router.post("/api/v1/agent-skills/install-mcp")
def install_agent_mcp(payload: dict[str, Any] | None = None):
    body = payload or {}
    raw_targets = body.get("targets")
    targets: list[str] | None = None
    if isinstance(raw_targets, list):
        targets = [str(t).strip().lower() for t in raw_targets if str(t).strip()]
    toolset = str(body.get("toolset") or "core").strip().lower()
    try:
        mcp_res = browser_cli.install_mcp_configs(targets=targets, toolset=toolset)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(
            422, detail={"code": "AGENT_MCP_INSTALL_ERROR", "message": str(exc)}
        ) from exc
    return {"data": {**browser_cli.detect_agent_skills(), "result": mcp_res}}


@router.post("/api/v1/agent-skills/uninstall")
def uninstall_agent_skills(payload: dict[str, Any] | None = None):
    body = payload or {}
    raw_targets = body.get("targets")
    targets: list[str] | None = None
    if isinstance(raw_targets, list):
        targets = [str(t).strip().lower() for t in raw_targets if str(t).strip()]
    remove_mcp = bool(body.get("remove_mcp", False))
    try:
        res = browser_cli.uninstall_skills(targets=targets, remove_mcp=remove_mcp)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(
            422, detail={"code": "AGENT_SKILL_UNINSTALL_ERROR", "message": str(exc)}
        ) from exc
    return {"data": {**browser_cli.detect_agent_skills(), "result": res}}
