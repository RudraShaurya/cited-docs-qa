"""OpenTelemetry tracing, exported to Azure Application Insights when
APPLICATIONINSIGHTS_CONNECTION_STRING is set.

Without it (local dev, CI) nothing is configured and every span is a no-op,
so the instrumented code paths cost nothing and need no Azure account.
"""

from opentelemetry import trace

from app.config import settings

tracer = trace.get_tracer("cited_docs_qa")

_configured = False


def configure_telemetry() -> bool:
    """Send traces, logs and request metrics to Application Insights. Idempotent."""
    global _configured
    if _configured or not settings.applicationinsights_connection_string:
        return _configured

    from azure.monitor.opentelemetry import configure_azure_monitor

    configure_azure_monitor(
        connection_string=settings.applicationinsights_connection_string,
        # Ship the app's structured JSON log events (app/logging.py) too.
        logger_name="cited_docs_qa",
    )
    _configured = True
    return True
