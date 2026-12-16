"""The tournament report as a file: the page opens in the browser, the rest downloads."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Request
from fastapi.responses import Response

from .deps import services

router = APIRouter()


@router.get("/api/tournament/report.{fmt}")
def report(request: Request, fmt: str, lang: Literal["es", "en"] = "es", download: bool = False):
    from ..tournament.service import MEDIA
    data = services(request).tournament.content(fmt, lang)
    name = f"{'torneo' if lang == 'es' else 'tournament'}.{fmt}"
    inline = fmt in ("html", "png") and not download
    headers = {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff", "X-Hoard-Raw": "1",       # the Pygmalion shell leaves the page as it is
               "Content-Disposition": f'{"inline" if inline else "attachment"}; filename="{name}"'}
    if fmt == "html":
        headers["Content-Security-Policy"] = "default-src 'none'; style-src 'unsafe-inline'; img-src data:"
    return Response(data, media_type=MEDIA[fmt], headers=headers)
