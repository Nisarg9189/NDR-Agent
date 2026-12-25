"""Rescues failed deliveries over chat."""

import os

# The runtime of the masking models reports usage to Microsoft unless this is set before its import.
os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")
