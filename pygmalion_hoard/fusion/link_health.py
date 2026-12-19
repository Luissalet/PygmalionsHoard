"""Static catalogue metadata for the studio's passive link probe."""


def link_health_definition():
    return {"name": "pygmalion_link_health",
            "description": "Check the HTTP tool connection. Comprobar la conexión HTTP de herramientas.",
            "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
            "annotations": {"readOnlyHint": True, "idempotentHint": True, "openWorldHint": False}}
