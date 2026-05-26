"""
Network condition simulator for the adaptive offloading pipeline.

Returns synthetic latency, bandwidth, and connectivity metrics for one of
four network conditions defined in the project (see paper Section 4.4):

    stable      : 10-49 ms latency,   no drops      (home WiFi / LTE)
    degraded    : 200-500 ms latency, 5% drops      (poor cellular)
    contention  : 501-1200 ms latency, 15% drops    (congested public network)
    offline     : no connectivity                   (signal loss)

The simulator does not actually degrade the network. Latency is realized by
the caller (apply_network_delay in adaptive_offloading.py) via time.sleep,
and packet drops by skipping the MQTT publish. The values returned here are
the inputs to the hybrid routing policy's "is the network healthy enough to
escalate to the cloud?" check.

The internal state names use the legacy keys from the original implementation
(STABLE / DEGRADED / HIGH_LATENCY / OFFLINE). External callers should use the
lowercase condition names ("stable", "degraded", "contention", "offline"),
which adaptive_offloading.py maps for them. Kept as-is rather than renamed
because changing them would break the existing results data and analysis
notebook, which key off these strings.
"""

import random
import time

# Internal state names. See module docstring for the rename note.
VALID_STATES = ("STABLE", "DEGRADED", "HIGH_LATENCY", "OFFLINE")


class NetworkSimulator:
    """Stateful network condition emitter.

    Holds a single "current condition" and returns synthetic metrics that
    match it on every call. The class is intentionally tiny — the only
    state it tracks is the current condition name — because the
    experimental design switches conditions between runs, not within a
    run.
    """

    def __init__(self, initial_state: str = "STABLE"):
        """Create a simulator. Defaults to STABLE so tests don't need to
        set a state before calling get_network_metrics()."""
        if initial_state not in VALID_STATES:
            raise ValueError(
                f"Invalid initial state: {initial_state!r}. "
                f"Expected one of {VALID_STATES}."
            )
        self.current_state = initial_state

    def set_state(self, state_name: str) -> None:
        """Switch to a new network condition.

        Raises ValueError on an unknown state. (The original code only
        printed and silently kept the previous state, which made
        experiment misconfiguration hard to spot.)
        """
        if state_name not in VALID_STATES:
            raise ValueError(
                f"Invalid network state: {state_name!r}. "
                f"Expected one of {VALID_STATES}."
            )
        self.current_state = state_name
        print(f"\n[Network Injector] Condition switched to: {self.current_state}")

    def get_network_metrics(self) -> tuple[float, float, bool]:
        """Sample one set of (latency_ms, bandwidth_mbps, is_connected) values
        for the current condition.

        Latency and bandwidth are drawn uniformly from condition-specific
        ranges so successive calls produce slightly different values, which
        mirrors real-world jitter and prevents the routing policy from
        accidentally caching one specific number.

        Offline returns a sentinel (9999 ms, 0 Mbps, False) so callers that
        only inspect numeric fields still see "very unhealthy" values rather
        than zeros that could be misread as great latency.
        """
        if self.current_state == "STABLE":
            return random.uniform(10, 49), random.uniform(10.0, 50.0), True
        if self.current_state == "DEGRADED":
            return random.uniform(200, 500), random.uniform(0.5, 2.0), True
        if self.current_state == "HIGH_LATENCY":
            return random.uniform(501, 1200), random.uniform(0.1, 0.5), True
        if self.current_state == "OFFLINE":
            return 9999.0, 0.0, False
        # Unreachable in practice because set_state validates, but being
        # defensive here means an unknown state surfaces as a loud error
        # rather than silently behaving like the last valid state.
        raise RuntimeError(f"Unknown network state: {self.current_state!r}")


# Smoke test entry point: cycle through all four conditions and print one
# sample from each. Useful for verifying the simulator runs at all after
# editing the ranges or adding a new state.
if __name__ == "__main__":
    print("--- Testing Network Simulation Wrapper ---")
    net = NetworkSimulator()
    for state in VALID_STATES:
        net.set_state(state)
        latency_ms, bandwidth_mbps, is_connected = net.get_network_metrics()
        status = "ONLINE" if is_connected else "OFFLINE"
        print(
            f"Metrics read -> Status: {status} | "
            f"Latency: {latency_ms:.2f} ms | "
            f"Bandwidth: {bandwidth_mbps:.2f} Mbps"
        )
        time.sleep(0.2)
