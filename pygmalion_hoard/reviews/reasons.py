"""The point of a review in one or two sentences, and the kind of change it asks for, taken from its own words.

Reviews run from two lines to several pages and mix what passed with what did not. ``brief`` picks the sentences that ask for something;
``kinds`` files them under a handful of headings so that a predicted reason can be compared with the real one without a judge."""

from __future__ import annotations

import re

KINDS: dict[str, str] = {
    "tests": r"(falta\w*|sin|añad\w+|incorpor\w+|ampl[ií]\w+|necesit\w+)[^.\n]{0,60}\b(prueba|test|regresi[oó]n|cobertura)|\bprueba\w* (no|falla|que falle)|no (hay|existe|cubre)[^.\n]{0,40}(prueba|test)",
    "behaviour": r"\b(falla\w*|excepci[oó]n|error|traceback|http ?[45]\d\d|rompe|se pierde|pierde|bloquea|cuelga|incorrect\w+|no (conserva|devuelve|guarda|actualiza|respeta|funciona|aparece|abre|cancela)|devuelve)\b",
    "regression": r"\b(regresi[oó]n|retira\w*|desaparec\w+|elimin\w+|deja de|antes (de|se|estaba)|ya no|reduce el cat[aá]logo|quita\w*)\b",
    "base": r"\b(rebas\w+|conflicto\w*|merge-tree|main (lleva|ha avanzado|avanz\w+)|master (lleva|ha)|no (es|fusiona|aplica) (limpi\w+|fast)|base (actual|antigua|vieja))\b",
    "visual": r"\b(contraste|p[ií]xel\w*|recort\w+|solap\w+|desbord\w+|m[oó]vil|390|se lee|legib\w+|captura\w*|color\w*|figura|dibuj\w+|paleta|sprite|silueta)\b",
    "text": r"\b(readme|redacci[oó]n|texto\w*|documentaci[oó]n|traducci[oó]n|frase\w*|ingl[eé]s|castellano|r[oó]tulo\w*|copy)\b",
    "evidence": r"\b(evidencia\w*|recibo\w*|no (se )?(puede|pude|pudo) (reproduc|comprob|verific)\w+|sin (medir|comprobar|verificar)|no (acredita|demuestra)|falta\w* (la )?(medida|medici[oó]n|captura))\b",
    "speed": r"\b(lent\w+|tard\w+|rendimiento|latencia|p95|memoria|vram|timeout|tiempo de espera)\b",
}
_KINDS = {k: re.compile(v, re.I) for k, v in KINDS.items()}
_ASKS = re.compile(r"\b(bloque\w+|hallazgo\w*|corr[ie]g\w+|debe\w*|hay que|hace falta|falta\w*|falla\w*|no (se|es|conserva|devuelve|incluye|hay|cubre|existe|guarda|aparece|cumple|pasa)|"
                   r"pierde|rompe|incumpl\w+|solicito|pido|necesit\w+|en vez de|en lugar de|sigue\w* (abiert|pendient|fallan)\w*|queda\w* (abiert|pendient)\w*|antes de aprobar|p[12]\b|must|should|missing|fails?)", re.I)
_PASSES = re.compile(r"\b(pasan|pasaron|pasa|passed|pass|correct[oa]s?|en verde|limpi[oa]s?|coinciden?|verificad[oa]s?|confirm\w+|aprobad[oa]s?|resuelt[oa]s?|sin conflictos)\b", re.I)
_NOISE = re.compile(r"\b[0-9a-f]{7,64}\b|`{1,3}|\*\*|^#+\s*|@[\w-]+|[A-Z]:[\\/]\S+", re.I | re.M)
_LEAD = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")


def sentences(text: str) -> list[str]:
    out = []
    for line in text.replace("\r", "").split("\n"):
        line = _LEAD.sub("", _NOISE.sub("", line)).strip(" :·-—|>")
        if len(line) < 12:
            continue
        out += [s.strip() for s in re.split(r"(?<=[.;!?])\s+(?=[A-ZÁÉÍÓÚÑ¿¡«\"(])", line) if len(s.strip()) >= 12]
    return out


def brief(text: str, limit: int = 260) -> str:
    """The sentence that asks for the change, with the next one when both fit; the first ones win a tie because findings come in order."""
    rows = sentences(text)
    if not rows:
        return ""
    best, top = 0, -99.0
    for i, s in enumerate(rows[:60]):
        score = 1.6 * min(3, len(_ASKS.findall(s))) - 1.2 * min(3, len(_PASSES.findall(s))) - 0.035 * i
        score += 0.6 if re.search(r"[\w/]+\.(py|js|jsx|ts|tsx|css|md|rs|go|cs)\b", s) else 0.0
        score -= 1.5 if re.match(r"(revis|cambios|voto|veredicto|resultado|submission|entorno|commit)", s, re.I) and len(s) < 90 else 0.0
        score -= 0.8 if len(s) < 30 else 0.0
        if score > top:
            best, top = i, score
    out = rows[best]
    if best + 1 < len(rows) and len(out) + len(rows[best + 1]) + 1 <= limit and not _PASSES.search(rows[best + 1]):
        out += " " + rows[best + 1]
    if len(out) > limit:
        out = out[:limit].rsplit(" ", 1)[0].rstrip(",;:") + "…"
    return re.sub(r"\s+", " ", out).strip()


def kinds(text: str, limit: int = 3) -> list[str]:
    """The headings that fit, the most mentioned first; ``behaviour`` when nothing else does."""
    counts = {k: len(p.findall(text)) for k, p in _KINDS.items()}
    ranked = sorted((k for k, n in counts.items() if n), key=lambda k: -counts[k])
    return ranked[:limit] or ["behaviour"]
