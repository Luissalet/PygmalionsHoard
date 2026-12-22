"""Requests for the tools nobody has asked for yet, written by the teacher model.

It is given two to four tools of one app at a time, so that each request asks for its tool and not for the one beside it, and it writes how
different people would ask: short, from a phone, telling the problem instead of the action, in Spanish and in English, following another
message or pointing at what is on screen.
"""

from __future__ import annotations

import collections
import random
import re
from typing import Any, Callable, Iterator

SYSTEM = ("Escribes mensajes realistas que la gente manda a un asistente personal que maneja sus aplicaciones. Te dan herramientas y escribes mensajes de personas que no "
          "saben que existen, pero cuya petición se resuelve justo con ellas. Contestas solo con las líneas pedidas.")
WAYS = {
    "es": "en español, natural, una frase de 8 a 20 palabras con un dato concreto",
    "corta": "en español, muy corta, de 2 a 5 palabras, como se escribe a alguien de confianza",
    "movil": "en español, escrita deprisa desde el móvil: sin tildes ni mayúsculas y con una errata",
    "larga": "en español, de 2 o 3 frases: primero cuenta la situación y al final lo que quiere",
    "problema": "en español, sin decir la acción: cuenta el problema y se entiende qué hace falta",
    "vago": "en español, coloquial y algo vaga, sin usar las palabras de la descripción",
    "en": "in English, natural, one sentence with a concrete detail",
    "en3": "in English, describing the problem instead of the action",
    "sigue": "dos mensajes seguidos en español: el primero ya contestado y el segundo corto, que solo se entiende con el primero. Formato: ANTES: … >>> AHORA: …",
    "delante": "en español, corta, señalando algo que tiene abierto («esto», «aquí»). Formato: DELANTE: (qué tiene delante, 3 a 8 palabras) >>> AHORA: …",
}
PEOPLE = ("una persona que dicta por voz mientras cocina", "un técnico de guardia por la noche", "una profesora de instituto", "alguien que acaba de instalar todo esto", "un autónomo "
          "que lleva sus cuentas", "una estudiante con prisa", "un jubilado que lo explica todo", "una diseñadora directa y seca")
GROUP = 4
Chat = Callable[[list[dict[str, str]], int], str]


def groups(tools: list[dict[str, Any]]) -> Iterator[list[dict[str, Any]]]:
    """Tools of the same app together, four at a time."""
    by_app: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for tool in tools:
        by_app[tool["app"]].append(tool)
    for rows in by_app.values():
        for i in range(0, len(rows), GROUP):
            yield rows[i:i + GROUP]


def ask(tools: list[dict[str, Any]], rng: random.Random) -> tuple[list[dict[str, str]], list[str]]:
    ways = list(WAYS)
    rng.shuffle(ways)
    lines = "\n".join(f"{i}. {WAYS[w]}" for i, w in enumerate(ways, 1))
    listed = "\n".join(f"{chr(65 + i)}) {' · '.join(t['text'].split(' · ')[1:])[:480]}" for i, t in enumerate(tools))
    text = (f"Aplicación: {tools[0]['app'] or 'el propio asistente (archivos, web, correo, notas, tareas)'}\nHerramientas:\n{listed}\n\n"
            f"Para cada herramienta escribe {len(ways)} mensajes de {len(ways)} personas distintas, cada uno sobre un caso inventado, con nombres y datos propios:\n{lines}\n\n"
            f"Una de las personas: {rng.choice(PEOPLE)}.\nReglas: que cada mensaje pida lo que hace su herramienta y no lo que hacen las otras; nunca el nombre de la herramienta ni "
            f"«herramienta», «id», «JSON» o «parámetro»; no repitas comienzos; no expliques nada.\nFormato: una línea «## A» con la letra de la herramienta y debajo sus {len(ways)} "
            f"mensajes numerados, uno por línea; luego «## B», y así con todas.")
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}], ways


def read(answer: str, tools: list[dict[str, Any]], ways: list[str]) -> list[dict[str, Any]]:
    """The rows of an answer; a line out of its place or without its two halves is left out."""
    rows: list[dict[str, Any]] = []
    current, last = -1, 0
    for line in answer.splitlines():
        head = re.match(r"\s*(?:#+|\*\*)\W*([A-D])\b", line)
        if head:
            current, last = ord(head[1]) - 65, 0
            continue
        found = re.match(r"\W*(\d+)\s*[.):]\s*(.+)", line)
        if not found or not 0 <= current < len(tools) or not last < int(found[1]) <= len(ways):
            continue
        last = int(found[1])
        way, text = ways[last - 1], found[2].strip().strip('"«»').strip()
        row = {"t": [tools[current]["id"]], "a": tools[current]["app"], "s": way}
        if way in ("sigue", "delante"):
            halves = re.match(r"(?:ANTES|DELANTE)\s*:\s*(.+?)\s*>+\s*(?:AHORA\s*:)?\s*(.+)", text)
            if halves:
                rows.append({**row, "c": halves[1].strip(' "«»()'), "q": halves[2].strip(' "«»')})
        elif ">>" not in text and len(text) > 2:
            rows.append({**row, "q": text})
    return rows


def write(tools: list[dict[str, Any]], chat: Chat, *, note: Callable[[int, int], None] = lambda _done, _all: None, failed: Callable[[str], None] = lambda _why: None,
          seed: int = 1) -> list[dict[str, Any]]:
    """Requests for these tools. A group whose answer fails is skipped; three failures in a row end it, and what is written stays."""
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    done, broken = 0, 0
    for part in groups(tools):
        messages, ways = ask(part, rng)
        try:
            rows += read(chat(messages, 700 * len(part) + 300), part, ways)
            broken = 0
        except Exception as exc:  # noqa: BLE001 — a server that stops answering does not lose what it already wrote
            failed(f"{type(exc).__name__}: {str(exc)[:160]}")
            broken += 1
            if broken >= 3:
                break
        done += len(part)
        note(done, len(tools))
    return rows
