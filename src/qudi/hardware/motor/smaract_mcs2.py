# -*- coding: utf-8 -*-

"""
Qudi hardware module to control a SmarAct MCS2 closed-loop positioner system
through the native SmarAct MCS2 SDK (``smaract.ctl`` Python wrapper around
``SmarActCTL.dll``).

Implements the qudi ``MotorInterface``. Positions and velocities are handled in
SI units (metre, metre/second) on the qudi side and converted to the picometre /
(picometre per second) units used by the MCS2 firmware.

Copyright (c) the qudi developers. See the AUTHORS.md file at the top-level
directory of this distribution and on
<https://github.com/Ulm-IQO/qudi-iqo-modules/>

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
from collections import OrderedDict

from qudi.core.configoption import ConfigOption
from qudi.util.mutex import RecursiveMutex
from qudi.interface.motor_interface import MotorInterface

import smaract.ctl as ctl


# Conversion factors between SI base units (qudi side) and MCS2 units.
_M_TO_PM = 1e12          # 1 metre   = 1e12 picometre
_PM_TO_M = 1e-12
_MPS_TO_PMPS = 1e12      # 1 m/s     = 1e12 pm/s
_MPS2_TO_PMPS2 = 1e12    # 1 m/s^2   = 1e12 pm/s^2


class SmarActMCS2(MotorInterface):
    """ Hardware module for a SmarAct MCS2 closed-loop stage.

    Example config for copy-paste:

    smaract_mcs2:
        module.Class: 'motor.smaract_mcs2.SmarActMCS2'
        options:
            locator: 'network:sn:MCS2-00013604'   # or 'auto' to take the first device found
            wait_for_movement: True                # block move_* until the target is reached
            move_timeout: 30.0                     # s, max wait per movement
            hold_time: 'infinite'                  # ms (int) or 'infinite' or 0 (off)
            default_acceleration: 0.01             # m/s^2, 0 disables acceleration control
            axes:
                x:
                    channel: 0
                    pos_min: -6.0e-3               # m (software limit)
                    pos_max:  6.0e-3               # m
                    velocity: 1.0e-3               # m/s default move velocity (0 = max)
                y:
                    channel: 1
                    pos_min: -10.0e-3
                    pos_max:  10.0e-3
                    velocity: 1.0e-3
                z:
                    channel: 2
                    pos_min: -8.0e-3
                    pos_max:  8.0e-3
                    velocity: 1.0e-3
    """

    _locator = ConfigOption('locator', 'auto', missing='warn')
    _wait_for_movement = ConfigOption('wait_for_movement', True, missing='nothing')
    _move_timeout = ConfigOption('move_timeout', 30.0, missing='nothing')
    _hold_time_cfg = ConfigOption('hold_time', 'infinite', missing='nothing')
    _default_acc = ConfigOption('default_acceleration', 0.0, missing='nothing')
    # Mapping of axis label -> {channel, pos_min, pos_max, velocity}
    _axes_cfg = ConfigOption('axes', missing='error')

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._lock = RecursiveMutex()
        self._handle = None
        self._axes = OrderedDict()   # label -> dict(channel, pos_min, pos_max, velocity)

    # ------------------------------------------------------------------ #
    #  Activation / deactivation
    # ------------------------------------------------------------------ #
    def on_activate(self):
        # --- parse axis configuration ---
        self._axes = OrderedDict()
        for label, axis_cfg in self._axes_cfg.items():
            if 'channel' not in axis_cfg:
                raise ValueError(f'SmarAct MCS2: axis "{label}" is missing the "channel" entry.')
            self._axes[label] = {
                'channel': int(axis_cfg['channel']),
                'pos_min': float(axis_cfg.get('pos_min', -10e-3)),
                'pos_max': float(axis_cfg.get('pos_max', 10e-3)),
                'velocity': float(axis_cfg.get('velocity', 1e-3)),
            }

        # --- resolve locator ---
        locator = self._locator
        if locator in (None, '', 'auto'):
            found = [l for l in ctl.FindDevices().split('\n') if l.strip()]
            if not found:
                raise IOError('SmarAct MCS2: no devices found by FindDevices().')
            locator = found[0]
            self.log.info(f'SmarAct MCS2: auto-selected device locator "{locator}".')

        # --- open device ---
        self._handle = ctl.Open(locator)
        serial = ctl.GetProperty_s(self._handle, 0, ctl.Property.DEVICE_SERIAL_NUMBER)
        n_channels = ctl.GetProperty_i32(self._handle, 0, ctl.Property.NUMBER_OF_CHANNELS)
        self.log.info(f'SmarAct MCS2: opened "{locator}" (serial {serial}, '
                      f'{n_channels} channels, lib {ctl.GetFullVersionString()}).')

        # --- validate channels and prepare each axis ---
        hold_time = self._resolve_hold_time()
        for label, ax in self._axes.items():
            ch = ax['channel']
            if not (0 <= ch < n_channels):
                self._close()
                raise ValueError(f'SmarAct MCS2: axis "{label}" channel {ch} is out of range '
                                 f'(device has {n_channels} channels).')
            state = ctl.GetProperty_i32(self._handle, ch, ctl.Property.CHANNEL_STATE)
            if not (state & ctl.ChannelState.SENSOR_PRESENT):
                self.log.warning(f'SmarAct MCS2: axis "{label}" (ch {ch}) reports no position '
                                 f'sensor; closed-loop moves will not work.')
            if not (state & ctl.ChannelState.IS_REFERENCED):
                self.log.warning(f'SmarAct MCS2: axis "{label}" (ch {ch}) is not referenced. '
                                 f'Absolute positions refer to the power-on origin. Call '
                                 f'reference_axes() to establish the physical reference mark.')
            # Hold time so the closed loop keeps holding the target position.
            ctl.SetProperty_i32(self._handle, ch, ctl.Property.HOLD_TIME, hold_time)

    def on_deactivate(self):
        with self._lock:
            if self._handle is not None:
                try:
                    for ax in self._axes.values():
                        ctl.Stop(self._handle, ax['channel'])
                except Exception:
                    pass
            self._close()

    def _close(self):
        if self._handle is not None:
            try:
                ctl.Close(self._handle)
            finally:
                self._handle = None

    def _resolve_hold_time(self):
        cfg = self._hold_time_cfg
        if isinstance(cfg, str) and cfg.lower() == 'infinite':
            return ctl.HOLD_TIME_INFINITE
        return int(cfg)

    # ------------------------------------------------------------------ #
    #  Interface: constraints
    # ------------------------------------------------------------------ #
    def get_constraints(self):
        """ Retrieve the hardware constraints for each axis. See MotorInterface. """
        constraints = OrderedDict()
        for label, ax in self._axes.items():
            constraints[label] = {
                'label': label,
                'unit': 'm',
                'ramp': None,
                'pos_min': ax['pos_min'],
                'pos_max': ax['pos_max'],
                'pos_step': _PM_TO_M,           # 1 pm resolution
                'vel_min': 0.0,
                'vel_max': 0.1,                 # 100 mm/s, generous upper bound
                'vel_step': _PM_TO_M,
                'acc_min': 0.0,
                'acc_max': None,
                'acc_step': None,
            }
        return constraints

    # ------------------------------------------------------------------ #
    #  Interface: movement
    # ------------------------------------------------------------------ #
    def move_rel(self, param_dict):
        """ Move given axes by a relative distance (in metre). """
        with self._lock:
            constraints = self.get_constraints()
            current = self.get_pos()
            started = []
            for label, distance in param_dict.items():
                if label not in self._axes:
                    self.log.warning(f'SmarAct MCS2: unknown axis "{label}" ignored.')
                    continue
                target = current[label] + float(distance)
                constr = constraints[label]
                if not (constr['pos_min'] <= target <= constr['pos_max']):
                    self.log.warning(
                        f'SmarAct MCS2: relative move of axis "{label}" by {distance} m would '
                        f'reach {target} m, outside limits [{constr["pos_min"]}, '
                        f'{constr["pos_max"]}] m. Command ignored.')
                    continue
                self._start_move(label, float(distance), ctl.MoveMode.CL_RELATIVE)
                started.append(label)
            if self._wait_for_movement:
                self._wait_until_stopped(started)
        return 0

    def move_abs(self, param_dict):
        """ Move given axes to an absolute position (in metre). """
        with self._lock:
            constraints = self.get_constraints()
            started = []
            for label, position in param_dict.items():
                if label not in self._axes:
                    self.log.warning(f'SmarAct MCS2: unknown axis "{label}" ignored.')
                    continue
                target = float(position)
                constr = constraints[label]
                if not (constr['pos_min'] <= target <= constr['pos_max']):
                    self.log.warning(
                        f'SmarAct MCS2: absolute move of axis "{label}" to {target} m is outside '
                        f'limits [{constr["pos_min"]}, {constr["pos_max"]}] m. Command ignored.')
                    continue
                self._start_move(label, target, ctl.MoveMode.CL_ABSOLUTE)
                started.append(label)
            if self._wait_for_movement:
                self._wait_until_stopped(started)
        return 0

    def _start_move(self, label, value_m, move_mode):
        """ Configure move mode/velocity/acceleration and issue a (non-blocking) Move. """
        ax = self._axes[label]
        ch = ax['channel']
        ctl.SetProperty_i32(self._handle, ch, ctl.Property.MOVE_MODE, move_mode)
        ctl.SetProperty_i64(self._handle, ch, ctl.Property.MOVE_VELOCITY,
                            int(round(ax['velocity'] * _MPS_TO_PMPS)))
        ctl.SetProperty_i64(self._handle, ch, ctl.Property.MOVE_ACCELERATION,
                            int(round(self._default_acc * _MPS2_TO_PMPS2)))
        ctl.Move(self._handle, ch, int(round(value_m * _M_TO_PM)), 0)

    def _wait_until_stopped(self, labels, timeout=None):
        """ Poll CHANNEL_STATE until the given axes stop actively moving (or timeout). """
        if not labels:
            return
        timeout = self._move_timeout if timeout is None else timeout
        deadline = time.monotonic() + timeout
        pending = list(labels)
        while pending and time.monotonic() < deadline:
            still = []
            for label in pending:
                ch = self._axes[label]['channel']
                state = ctl.GetProperty_i32(self._handle, ch, ctl.Property.CHANNEL_STATE)
                if state & ctl.ChannelState.ACTIVELY_MOVING:
                    still.append(label)
            pending = still
            if pending:
                time.sleep(0.02)
        if pending:
            self.log.warning(f'SmarAct MCS2: movement timeout after {timeout} s for axes '
                             f'{pending}; positions may not have settled.')

    def abort(self):
        """ Stop movement of all configured axes immediately. """
        with self._lock:
            for ax in self._axes.values():
                try:
                    ctl.Stop(self._handle, ax['channel'])
                except ctl.Error as err:
                    self.log.error(f'SmarAct MCS2: Stop failed on channel {ax["channel"]}: {err}')
                    return -1
        self.log.info('SmarAct MCS2: all axes stopped.')
        return 0

    # ------------------------------------------------------------------ #
    #  Interface: readout
    # ------------------------------------------------------------------ #
    def get_pos(self, param_list=None):
        """ Get current position(s) in metre. """
        with self._lock:
            labels = self._select_labels(param_list)
            pos = {}
            for label in labels:
                ch = self._axes[label]['channel']
                pos[label] = ctl.GetProperty_i64(self._handle, ch, ctl.Property.POSITION) * _PM_TO_M
        return pos

    def get_status(self, param_list=None):
        """ Get the raw MCS2 channel-state bitmask per axis.

        Bits of interest (see ctl.ChannelState): ACTIVELY_MOVING, CLOSED_LOOP_ACTIVE,
        SENSOR_PRESENT, IS_REFERENCED, IS_CALIBRATED, END_STOP_REACHED, ...
        """
        with self._lock:
            labels = self._select_labels(param_list)
            status = {}
            for label in labels:
                ch = self._axes[label]['channel']
                status[label] = ctl.GetProperty_i32(self._handle, ch, ctl.Property.CHANNEL_STATE)
        return status

    def get_velocity(self, param_list=None):
        """ Get the configured move velocity per axis in m/s. """
        with self._lock:
            labels = self._select_labels(param_list)
            vel = {}
            for label in labels:
                ch = self._axes[label]['channel']
                vel[label] = ctl.GetProperty_i64(self._handle, ch, ctl.Property.MOVE_VELOCITY) * _PM_TO_M
        return vel

    def set_velocity(self, param_dict):
        """ Set the move velocity per axis (in m/s). 0 disables velocity control (max speed). """
        with self._lock:
            constraints = self.get_constraints()
            for label, velocity in param_dict.items():
                if label not in self._axes:
                    self.log.warning(f'SmarAct MCS2: unknown axis "{label}" ignored.')
                    continue
                v = float(velocity)
                constr = constraints[label]
                if not (constr['vel_min'] <= v <= constr['vel_max']):
                    self.log.warning(
                        f'SmarAct MCS2: velocity {v} m/s for axis "{label}" outside '
                        f'[{constr["vel_min"]}, {constr["vel_max"]}] m/s. Command ignored.')
                    continue
                ch = self._axes[label]['channel']
                self._axes[label]['velocity'] = v
                ctl.SetProperty_i64(self._handle, ch, ctl.Property.MOVE_VELOCITY,
                                    int(round(v * _MPS_TO_PMPS)))
        return 0

    # ------------------------------------------------------------------ #
    #  Interface: calibration + extra (referencing)
    # ------------------------------------------------------------------ #
    def calibrate(self, param_list=None):
        """ Run the MCS2 sensor calibration sequence for the given axes.

        WARNING: calibration performs a movement of up to several mm. Make sure the
        positioners can move freely. Calibration data is stored persistently, so this
        normally only needs to be done once per mechanical setup.

        @return int: error code (0:OK, -1:error)
        """
        with self._lock:
            labels = self._select_labels(param_list)
            for label in labels:
                ch = self._axes[label]['channel']
                try:
                    ctl.SetProperty_i32(self._handle, ch, ctl.Property.CALIBRATION_OPTIONS, 0)
                    ctl.Calibrate(self._handle, ch)
                    self.log.info(f'SmarAct MCS2: calibration started on axis "{label}" (ch {ch}).')
                except ctl.Error as err:
                    self.log.error(f'SmarAct MCS2: calibration failed on axis "{label}": {err}')
                    return -1
            self._wait_until_stopped(labels, timeout=max(self._move_timeout, 60.0))
        return 0

    def reference_axes(self, param_list=None, velocity=1e-3, acceleration=0.01,
                       reverse=False, auto_zero=False, abort_on_endstop=True):
        """ Run the referencing sequence to establish the absolute physical origin.

        WARNING: referencing moves the positioner until the reference mark is found.
        Make sure the positioners can move freely. Not part of MotorInterface; call
        it from the qudi console/notebook when needed.

        @param bool reverse: search in the opposite (REVERSE_DIR) direction. Use this if
                             a reference attempt ran into the end stop without finding the
                             mark (channel state END_STOP_REACHED | MOVEMENT_FAILED).
        @param bool auto_zero: set the position to 0 at the reference mark (AUTO_ZERO).
        @param bool abort_on_endstop: abort if an end stop is hit before the mark
                                      (ABORT_ON_ENDSTOP). Set False to keep searching.
        @return int: error code (0:OK, -1:error)
        """
        options = 0
        if reverse:
            options |= ctl.ReferencingOption.REVERSE_DIR
        if auto_zero:
            options |= ctl.ReferencingOption.AUTO_ZERO
        if abort_on_endstop:
            options |= ctl.ReferencingOption.ABORT_ON_ENDSTOP
        with self._lock:
            labels = self._select_labels(param_list)
            for label in labels:
                ch = self._axes[label]['channel']
                try:
                    ctl.SetProperty_i32(self._handle, ch, ctl.Property.REFERENCING_OPTIONS, options)
                    ctl.SetProperty_i64(self._handle, ch, ctl.Property.MOVE_VELOCITY,
                                        int(round(velocity * _MPS_TO_PMPS)))
                    ctl.SetProperty_i64(self._handle, ch, ctl.Property.MOVE_ACCELERATION,
                                        int(round(acceleration * _MPS2_TO_PMPS2)))
                    ctl.Reference(self._handle, ch)
                    self.log.info(f'SmarAct MCS2: referencing started on axis "{label}" (ch {ch}, '
                                  f'options=0x{options:X}).')
                except ctl.Error as err:
                    self.log.error(f'SmarAct MCS2: referencing failed on axis "{label}": {err}')
                    return -1
            self._wait_until_stopped(labels, timeout=max(self._move_timeout, 120.0))
            # Report outcome per axis.
            ok = True
            for label in labels:
                ch = self._axes[label]['channel']
                state = ctl.GetProperty_i32(self._handle, ch, ctl.Property.CHANNEL_STATE)
                if state & ctl.ChannelState.IS_REFERENCED:
                    self.log.info(f'SmarAct MCS2: axis "{label}" referenced; position now '
                                  f'{ctl.GetProperty_i64(self._handle, ch, ctl.Property.POSITION)*_PM_TO_M} m.')
                else:
                    ok = False
                    self.log.warning(f'SmarAct MCS2: axis "{label}" NOT referenced after sequence '
                                     f'(state 0x{state:08X}).')
        return 0 if ok else -1

    def set_zero(self, param_dict=None):
        """ Manually define the current (or a given) position as a new coordinate value.

        Writes the MCS2 POSITION property, i.e. redefines the logical position of an axis
        without moving it. Use this as a manual origin when automatic referencing is not
        available. Not part of MotorInterface; call from the qudi console/notebook.

        @param dict param_dict: optional {axis_label: new_position_value_in_m}. Axes not
                                listed (or if param_dict is None) are set to 0.0 m at their
                                current physical location. Usage e.g. {'x': 0.0, 'y': 0.0}.
        @return int: error code (0:OK, -1:error)
        """
        with self._lock:
            labels = list(param_dict.keys()) if param_dict else list(self._axes.keys())
            for label in labels:
                if label not in self._axes:
                    self.log.warning(f'SmarAct MCS2: unknown axis "{label}" ignored.')
                    continue
                ch = self._axes[label]['channel']
                new_val = 0.0 if not param_dict else float(param_dict[label])
                try:
                    old = ctl.GetProperty_i64(self._handle, ch, ctl.Property.POSITION) * _PM_TO_M
                    ctl.SetProperty_i64(self._handle, ch, ctl.Property.POSITION,
                                        int(round(new_val * _M_TO_PM)))
                    self.log.info(f'SmarAct MCS2: axis "{label}" zero set: {old} m -> '
                                  f'now reads {new_val} m (no movement).')
                except ctl.Error as err:
                    self.log.error(f'SmarAct MCS2: set_zero failed on axis "{label}": {err}')
                    return -1
        return 0

    # ------------------------------------------------------------------ #
    #  Helpers
    # ------------------------------------------------------------------ #
    def _select_labels(self, param_list):
        if param_list:
            return [l for l in param_list if l in self._axes]
        return list(self._axes.keys())
