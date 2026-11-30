import nidaqmx
from nidaqmx import stream_readers
from nidaqmx.constants import (
    TerminalConfiguration,
    Edge,
    AcquisitionType
)

import numpy as np
import time
import matplotlib.pyplot as plt
import DE_alg_RRC


# DAQ settings
DEV = "Dev4"
TRIG_SRC = "PFI0"

AI_CH = ["ai0", "ai1"]
AO_CH = ["ao0"]

T_TO_CHRG = 0.05
SAMPLING_RATE = 100000

NO_OF_SAMPLES = int(T_TO_CHRG * SAMPLING_RATE)

AO_VS = 5.0

samples_buf = None


# Initialize DAQ device
def initialize_device(
    dev,
    ai_channels,
    ao_channels,
    trig_src,
    no_of_samples,
    sampling_rate
):
    global samples_buf

    samples_buf = np.zeros(
        (len(ai_channels), no_of_samples)
    )

    ai_task = nidaqmx.Task("AI TASK")

    for channel in ai_channels:
        ai_task.ai_channels.add_ai_voltage_chan(
            dev + "/" + channel,
            channel,
            terminal_config=TerminalConfiguration.RSE
        )

    ai_task.timing.cfg_samp_clk_timing(
        sampling_rate,
        sample_mode=AcquisitionType.FINITE,
        samps_per_chan=no_of_samples
    )

    # Digital rising-edge start trigger
    ai_task.triggers.start_trigger.cfg_dig_edge_start_trig(
        trigger_source=f"/{dev}/{trig_src}",
        trigger_edge=Edge.RISING
    )

    ai_task.in_stream.auto_start = False

    reader = stream_readers.AnalogMultiChannelReader(
        ai_task.in_stream
    )

    ao_task = nidaqmx.Task("AO TASK")

    for channel in ao_channels:
        ao_task.ao_channels.add_ao_voltage_chan(
            dev + "/" + channel,
            channel
        )

    return ai_task, ao_task, reader


# Generate voltage step and collect samples
def start_tasks(
    ai_task,
    ao_task,
    reader,
    ao_Vs,
    t_to_dischrg=0.1
):
    global samples_buf

    # Discharge capacitor
    ao_task.write(0.0, auto_start=True)
    time.sleep(t_to_dischrg)

    # Start AI task and wait for trigger
    ai_task.start()

    try:
        # Generate rising edge
        ao_task.write(ao_Vs)

        # Read all required samples
        reader.read_many_sample(
            samples_buf,
            number_of_samples_per_channel=NO_OF_SAMPLES,
            timeout=10.0
        )

    finally:
        ao_task.write(0.0)
        ai_task.stop()

    time.sleep(t_to_dischrg)


# Generate graph
def generate_graph(
    ax,
    xdata,
    ydata,
    title,
    xlabel,
    ylabel,
    label=None
):
    ax.plot(xdata, ydata, label=label)

    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

    ax.grid(True)

    if label is not None:
        ax.legend()


# Initialize device
ai_task, ao_task, reader = initialize_device(
    DEV,
    AI_CH,
    AO_CH,
    TRIG_SRC,
    NO_OF_SAMPLES,
    SAMPLING_RATE
)


try:

    # Acquire experimental data
    start_tasks(
        ai_task,
        ao_task,
        reader,
        AO_VS
    )

    # Time axis
    xdata = np.arange(NO_OF_SAMPLES) / SAMPLING_RATE

    # Measured signals
    capacitor_charging_curve = samples_buf[0].copy()
    input_voltage = samples_buf[1].copy()

    # Differential Evolution parameters
    popsize = 15
    its = 50
    mut = 0.3
    crossp = 0.9

    # Parameter bounds: R1, R2, C
    bounds = [
        (22E3, 22E3),
        (1, 15E3),
        (0.1E-6, 5E-6)
    ]

    # Run Differential Evolution
    de_result = DE_alg_RRC.main(
        xdata,
        capacitor_charging_curve,
        [
            popsize,
            its,
            mut,
            crossp,
            bounds,
            AO_VS
        ]
    )

    # Extract results
    params = de_result[0]
    err = np.asarray(de_result[1])
    opt_curves = de_result[2]

    R1 = params[:, 0]
    R2 = params[:, 1]
    C = params[:, 2]

    opt_curve = opt_curves[-1]

    # Print final results
    print("\n--- FINAL RESULTS ---")

    print(f"R1 = {R1[-1]:.2f} Ohm")
    print(f"R2 = {R2[-1]:.2f} Ohm")
    print(f"R2 = {R2[-1]/1000:.4f} kOhm")
    print(f"C = {C[-1]*1E6:.4f} uF")
    print(f"RMSE = {err[-1]:.6f} V")

    # Save experimental data
    np.savetxt(
        "Task3_measurement.csv",
        np.column_stack((
            xdata,
            input_voltage,
            capacitor_charging_curve,
            opt_curve
        )),
        delimiter=",",
        header="Time_s,AO0_V,AI0_V,Fitted_V",
        comments=""
    )

    # Create graphs
    fig, axes = plt.subplots(
        3,
        2,
        figsize=(12, 9)
    )

    # Input voltage
    generate_graph(
        axes[0, 0],
        xdata,
        input_voltage,
        "Input voltage AO0",
        "Time (s)",
        "Voltage (V)",
        "AO0"
    )

    # Measured and fitted charging curve
    axes[0, 1].plot(
        xdata,
        capacitor_charging_curve,
        label="Measured voltage"
    )

    axes[0, 1].plot(
        xdata,
        opt_curve,
        "--",
        label="Fitted curve"
    )

    axes[0, 1].set_title("Capacitor charging curve")
    axes[0, 1].set_xlabel("Time (s)")
    axes[0, 1].set_ylabel("Voltage (V)")
    axes[0, 1].legend()
    axes[0, 1].grid(True)

    # RMSE convergence
    generate_graph(
        axes[1, 0],
        np.arange(len(err)),
        err,
        "DE convergence",
        "Iteration",
        "RMSE (V)"
    )

    # R1 iterations
    generate_graph(
        axes[1, 1],
        np.arange(len(R1)),
        R1 / 1000,
        "R1",
        "Iteration",
        "Resistance (kOhm)"
    )

    # R2 iterations
    generate_graph(
        axes[2, 0],
        np.arange(len(R2)),
        R2 / 1000,
        "R2 optimization",
        "Iteration",
        "Resistance (kOhm)"
    )

    # C iterations
    generate_graph(
        axes[2, 1],
        np.arange(len(C)),
        C * 1E6,
        "C optimization",
        "Iteration",
        "Capacitance (uF)"
    )

    plt.tight_layout()

    plt.savefig(
        "Task3_results.png",
        dpi=200
    )

    plt.show()


finally:
    try:
        ao_task.write(0.0, auto_start=True)
    finally:
        ai_task.close()
        ao_task.close()