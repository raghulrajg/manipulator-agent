"""pytest fixtures.

test_pick_runner.test_real_broker(host) checks MqttLink through a real MQTT
broker. Run as a script it takes the broker from --broker HOST; under pytest
the broker comes from MQTT_TEST_BROKER, and the test is skipped when that is
not set (CI installs mosquitto and sets it).
"""
import os

import pytest


@pytest.fixture
def host():
    broker = os.environ.get("MQTT_TEST_BROKER")
    if not broker:
        pytest.skip("set MQTT_TEST_BROKER=<host> to run the real-broker test")
    return broker
