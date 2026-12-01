
import nidaqmx
from nidaqmx.constants import TerminalConfiguration

DEV = "Dev8"
VOLTAGE = 0.5

with nidaqmx.Task() as ao, nidaqmx.Task() as ai:

    # Analog output
    ao.ao_channels.add_ao_voltage_chan(DEV + "/ao0")

    # Analog input
    ai.ai_channels.add_ai_voltage_chan(
        DEV + "/ai0",
        terminal_config=TerminalConfiguration.RSE
    )

    try:
        # Generate 0.5 V
        ao.write(VOLTAGE)

        # Measure voltage
        measured = ai.read()

        print("Generated voltage:", VOLTAGE, "V")
        print("Measured voltage:", measured, "V")

    finally:
        ao.write(0.0)
