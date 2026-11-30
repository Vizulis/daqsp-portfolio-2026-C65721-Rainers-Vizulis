import nidaqmx
import time
from nidaqmx.constants import TerminalConfiguration

with nidaqmx.Task() as ai_task, nidaqmx.Task() as ao_task:

    ai_task.ai_channels.add_ai_voltage_chan(
        "Dev4/ai0",
        terminal_config=TerminalConfiguration.RSE
    )

    ao_task.ao_channels.add_ao_voltage_chan(
        "Dev4/ao0"
    )

    try:
        for voltage in [0.0, 3.0, 5.0]:
            ao_task.write(voltage)
            time.sleep(0.5)

            datapoint = ai_task.read()

            print(f"AO0 = {voltage:.2f} V, AI0 = {datapoint:.6f} V")
    finally:
        ao_task.write(0.0)