# -*- coding: utf-8 -*-

"""
Qudi hardware module for Rohde & Schwarz SMBV100B Vector Signal Generator.

Connects via TCPIP/HiSLIP using pyvisa-py (no NI-VISA required).
Supports CW mode, hardware step-sweep, and list-mode sweep.

Copyright (c) 2021, the qudi developers. See the AUTHORS.md file at the top-level directory of this
distribution and on <https://github.com/Ulm-IQO/qudi-iqo-modules/>

This file is part of qudi.

Qudi is free software: you can redistribute it and/or modify it under the terms of
the GNU Lesser General Public License as published by the Free Software Foundation,
either version 3 of the License, or (at your option) any later version.

Qudi is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY;
without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
See the GNU Lesser General Public License for more details.

You should have received a copy of the GNU Lesser General Public License along with qudi.
If not, see <https://www.gnu.org/licenses/>.
"""

import time
import numpy as np

try:
    import pyvisa as visa
except ImportError:
    import visa

from qudi.util.mutex import Mutex
from qudi.core.configoption import ConfigOption
from qudi.interface.microwave_interface import MicrowaveInterface, MicrowaveConstraints
from qudi.util.enums import SamplingOutputMode


class MicrowaveSmbv100b(MicrowaveInterface):
    """Hardware module for R&S SMBV100B Vector Signal Generator.

    Connects via TCPIP/HiSLIP — no GPIB or NI-VISA needed, only pyvisa-py.
    Supports CW, equidistant sweep (hardware step-sweep), and jump-list (list mode).
    Both scan modes use an external trigger to step through frequencies.

    Install dependency in qudi-core env before use:
        pip install pyvisa-py

    Example config for copy-paste:

    mw_source_smbv100b:
        module.Class: 'microwave.mw_source_smbv100b.MicrowaveSmbv100b'
        options:
            visa_address: 'TCPIP0::192.168.2.2::hislip0::INSTR'
            comm_timeout: 10        # seconds, optional
            rising_edge_trigger: True  # optional
            max_power: null         # dBm cap, optional
    """

    _visa_address = ConfigOption('visa_address', missing='error')
    _comm_timeout = ConfigOption('comm_timeout', default=10, missing='warn')
    _rising_edge_trigger = ConfigOption('rising_edge_trigger', default=True, missing='info')
    _max_power = ConfigOption('max_power', default=None)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._thread_lock = Mutex()
        self._rm = None
        self._device = None
        self._constraints = None
        self._cw_power = -20.0
        self._cw_frequency = 2.87e9
        self._scan_power = -20.0
        self._scan_frequencies = None
        self._scan_mode = SamplingOutputMode.EQUIDISTANT_SWEEP
        self._scan_sample_rate = 0.0

    def on_activate(self):
        """Open VISA connection and read back current device state."""
        self._rm = visa.ResourceManager('@py')
        self._device = self._rm.open_resource(
            self._visa_address,
            timeout=int(self._comm_timeout * 1000)
        )
        # Increase chunk size for long list transfers
        self._device.chunk_size = 102400

        idn = self._device.query('*IDN?')
        self.log.info(f'Connected to: {idn.strip()}')
        self._command_wait('*CLS')

        power_cap = 18.0 if self._max_power is None else max(-120.0, float(self._max_power))
        self._constraints = MicrowaveConstraints(
            power_limits=(-120.0, power_cap),
            frequency_limits=(9e3, 6e9),
            scan_size_limits=(2, 10001),
            sample_rate_limits=(0.1, 100.0),
            scan_modes=(SamplingOutputMode.EQUIDISTANT_SWEEP, SamplingOutputMode.JUMP_LIST)
        )

        self._cw_frequency = float(self._device.query(':FREQ?'))
        self._cw_power = float(self._device.query(':POW?'))
        self._scan_power = self._cw_power

    def on_deactivate(self):
        """Close VISA connection."""
        try:
            self._device.close()
        finally:
            self._rm.close()
            self._device = None
            self._rm = None

    # ------------------------------------------------------------------
    # MicrowaveInterface properties
    # ------------------------------------------------------------------

    @property
    def constraints(self):
        return self._constraints

    @property
    def is_scanning(self):
        with self._thread_lock:
            return (self.module_state() != 'idle') and not self._in_cw_mode()

    @property
    def cw_power(self):
        with self._thread_lock:
            return self._cw_power

    @property
    def cw_frequency(self):
        with self._thread_lock:
            return self._cw_frequency

    @property
    def scan_power(self):
        with self._thread_lock:
            return self._scan_power

    @property
    def scan_frequencies(self):
        with self._thread_lock:
            return self._scan_frequencies

    @property
    def scan_mode(self):
        with self._thread_lock:
            return self._scan_mode

    @property
    def scan_sample_rate(self):
        with self._thread_lock:
            return self._scan_sample_rate

    # ------------------------------------------------------------------
    # MicrowaveInterface methods
    # ------------------------------------------------------------------

    def set_cw(self, frequency, power):
        """Configure CW frequency and power without enabling output."""
        with self._thread_lock:
            if self.module_state() != 'idle':
                raise RuntimeError('Cannot set CW parameters while output is active.')
            self._assert_cw_parameters_args(frequency, power)

            if not self._in_cw_mode():
                self._command_wait(':FREQ:MODE CW')
            self._command_wait(f':FREQ {frequency:.6f}')
            self._command_wait(f':POW {power:.4f}')
            self._cw_frequency = float(self._device.query(':FREQ?'))
            self._cw_power = float(self._device.query(':POW?'))

    def cw_on(self):
        """Enable CW microwave output."""
        with self._thread_lock:
            if self.module_state() != 'idle':
                if self._in_cw_mode():
                    return
                raise RuntimeError('Cannot start CW output: scan is running.')

            if not self._in_cw_mode():
                self._command_wait(':FREQ:MODE CW')
                self._command_wait(f':FREQ {self._cw_frequency:.6f}')
                self._command_wait(f':POW {self._cw_power:.4f}')

            self._device.write(':OUTP:STAT ON')
            self._device.write('*WAI')
            while int(float(self._device.query(':OUTP:STAT?'))) == 0:
                time.sleep(0.2)
            self.module_state.lock()

    def configure_scan(self, power, frequencies, mode, sample_rate):
        """Configure a frequency scan (does not start output)."""
        with self._thread_lock:
            if self.module_state() != 'idle':
                raise RuntimeError('Cannot configure scan while output is active.')
            self._assert_scan_configuration_args(power, frequencies, mode, sample_rate)

            self._scan_sample_rate = sample_rate
            self._scan_power = power
            self._scan_mode = mode
            if mode == SamplingOutputMode.EQUIDISTANT_SWEEP:
                self._scan_frequencies = tuple(frequencies)
            else:
                self._scan_frequencies = np.asarray(frequencies, dtype=np.float64)

            self._write_scan()
            self._set_trigger_edge()

    def start_scan(self):
        """Enable scan output (waits for external triggers to step frequencies)."""
        with self._thread_lock:
            if self.module_state() != 'idle':
                if not self._in_cw_mode():
                    return
                raise RuntimeError('Cannot start scan: CW output is active.')
            if self._scan_frequencies is None:
                raise RuntimeError('No scan configured. Call configure_scan() first.')

            hw_mode = 'LIST' if self._scan_mode == SamplingOutputMode.JUMP_LIST else 'SWEEP'
            if self._in_cw_mode():
                self._command_wait(f':FREQ:MODE {hw_mode}')

            self._device.write(':OUTP:STAT ON')
            self._device.write('*WAI')
            while int(float(self._device.query(':OUTP:STAT?'))) == 0:
                time.sleep(0.2)
            self.module_state.lock()

    def off(self):
        """Switch off all microwave output."""
        with self._thread_lock:
            if self.module_state() == 'idle':
                return
            self._device.write(':OUTP:STAT OFF')
            self._device.write('*WAI')
            while int(float(self._device.query(':OUTP:STAT?'))) != 0:
                time.sleep(0.2)
            self.module_state.unlock()

    def reset_scan(self):
        """Reset scan to the first frequency point without stopping output."""
        with self._thread_lock:
            if self.module_state() == 'idle':
                return
            if self._in_cw_mode():
                raise RuntimeError('Cannot reset scan: CW output is active.')
            if self._scan_mode == SamplingOutputMode.EQUIDISTANT_SWEEP:
                self._command_wait(':ABOR:SWE')
            else:
                self._command_wait(':LIST:RES')

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _command_wait(self, command):
        """Send SCPI command and block until the device acknowledges completion."""
        self._device.write(command)
        self._device.write('*WAI')
        while int(float(self._device.query('*OPC?'))) != 1:
            time.sleep(0.2)

    def _in_cw_mode(self):
        return self._device.query(':FREQ:MODE?').strip().lower() == 'cw'

    def _write_scan(self):
        """Program the device with the current scan configuration."""
        if self._scan_mode == SamplingOutputMode.EQUIDISTANT_SWEEP:
            start, stop, points = self._scan_frequencies
            step = (stop - start) / (points - 1)

            self._command_wait(':FREQ:MODE SWEEP')
            self._device.write(':SWE:MODE STEP')
            self._device.write(':SWE:SPAC LIN')
            self._device.write('*WAI')
            # Start one step below so the first trigger lands on `start`
            self._device.write(f':FREQ:START {start - step:.6f}')
            self._device.write(f':FREQ:STOP {stop:.6f}')
            self._device.write(f':SWE:STEP:LIN {step:.6f}')
            self._device.write('*WAI')
            self._device.write(f':POW {self._scan_power:.4f}')
            self._device.write('*WAI')
            self._command_wait(':TRIG:FSW:SOUR EXT')
        else:
            freq_str = ','.join(f'{f:.6f}' for f in self._scan_frequencies)
            pow_str = ','.join(f'{self._scan_power:.4f}' for _ in self._scan_frequencies)

            self._command_wait(':FREQ:MODE LIST')
            self._command_wait(f':LIST:FREQ {freq_str}')
            self._command_wait(f':LIST:POW {pow_str}')
            self._command_wait(':LIST:MODE STEP')
            self._command_wait(':LIST:TRIG:SOUR EXT')

    def _set_trigger_edge(self):
        edge = 'POS' if self._rising_edge_trigger else 'NEG'
        self._command_wait(f':TRIG1:SLOP {edge}')
