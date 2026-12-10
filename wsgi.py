"""Production WSGI entrypoint for Gunicorn / cloud hosting."""

from __future__ import annotations

from app import create_app

app = create_app(eager_load=True)
