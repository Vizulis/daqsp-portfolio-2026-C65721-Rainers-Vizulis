import nidaqmx
from nidaqmx import stream_readers
from nidaqmx.constants import (
    TerminalConfiguration,
    Edge,
    AcquisitionType
)

import numpy as np
import time
import DE_alg_RRC


# DAQ settings
DEV = "Dev4"
TRIG_SRC = "PFI0"

SAMPLING_RATE = 100000
T_TO_CHRG = 0.05
NO_OF_SAMPLES = int(T_TO_CHRG * SAMPLING_RATE)

AO_VS = 5.0

# Differential Evolution settings
popsize = 30
its = 150
mut = 0.8
crossp = 0.9

bounds = [
    (22E3, 22E3),
    (1, 15E3),
    (0.1E-6, 5E-6)
]

# Measurement buffer
samples_buf = np.zeros((2, NO_OF_SAMPLES))

# Time axis
xdata = np.arange(NO_OF_SAMPLES) / SAMPLING_RATE


with nidaqmx.Task() as ai_task, nidaqmx.Task() as ao_task:

    # Analog inputs
    ai_task.ai_channels.add_ai_voltage_chan(
        DEV + "/ai0",
        terminal_config=TerminalConfiguration.RSE
    )

    ai_task.ai_channels.add_ai_voltage_chan(
        DEV + "/ai1",
        terminal_config=TerminalConfiguration.RSE
    )

    # Analog output
    ao_task.ao_channels.add_ao_voltage_chan(
        DEV + "/ao0"
    )

    # Sampling configuration
    ai_task.timing.cfg_samp_clk_timing(
        SAMPLING_RATE,
        sample_mode=AcquisitionType.FINITE,
        samps_per_chan=NO_OF_SAMPLES
    )

    # Digital start trigger
    ai_task.triggers.start_trigger.cfg_dig_edge_start_trig(
        trigger_source=f"/{DEV}/{TRIG_SRC}",
        trigger_edge=Edge.RISING
    )

    ai_task.in_stream.auto_start = False

    reader = stream_readers.AnalogMultiChannelReader(
        ai_task.in_stream
    )

    cycle = 0

    print("Continuous RRC measurement started")
    print("Press Ctrl+C to stop.\n")

    try:

        while True:

            cycle += 1

            # Discharge capacitor
            ao_task.write(0.0, auto_start=True)
            time.sleep(0.1)

            # Start acquisition
            ai_task.start()

            try:
                # Generate voltage step
                ao_task.write(AO_VS)

                # Acquire samples
                reader.read_many_sample(
                    samples_buf,
                    number_of_samples_per_channel=NO_OF_SAMPLES,
                    timeout=10.0
                )

            finally:
                ao_task.write(0.0)
                ai_task.stop()

            # Measured capacitor voltage
            measured_voltage = samples_buf[0].copy()

            # Differential Evolution optimization
            result = DE_alg_RRC.main(
                xdata,
                measured_voltage,
                [
                    popsize,
                    its,
                    mut,
                    crossp,
                    bounds,
                    AO_VS
                ]
            )

            # Select only the best final parameters
            best_params = result[0][-1]
            best_error = result[1][-1]

            R1, R2, C = best_params

            # Print final result of measurement cycle
            print(
                f"Cycle {cycle:03d} | "
                f"R1 = {R1/1000:.2f} kOhm | "
                f"R2 = {R2/1000:.4f} kOhm | "
                f"C = {C*1E6:.4f} uF | "
                f"RMSE = {best_error:.6f} V"
            )

            time.sleep(0.2)

    except KeyboardInterrupt:
        print("\nMeasurement stopped.")

    finally:
        ao_task.write(0.0, auto_start=True)