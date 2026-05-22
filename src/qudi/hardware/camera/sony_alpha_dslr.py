# -*- coding: utf-8 -*-
"""
qudi hardware module — Sony Alpha DSLR/SLT via direct USB (PTP protocol).

Copyright (c) 2024, the qudi developers. See the AUTHORS.md file at the top-level directory of
this distribution and on <https://github.com/Ulm-IQO/qudi-iqo-modules/>

This file is part of qudi.

Qudi is free software: you can redistribute it and/or modify it under the terms of
the GNU Lesser General Public License as published by the Free Software Foundation,
either version 3 of the License, or (at your option) any later version.

Qudi is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY;
without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
See the GNU Lesser General Public License for more details.

You should have received a copy of the GNU Lesser General Public License along with qudi.
If not, see <https://www.gnu.org/licenses/>.

---

Direkte USB-Anbindung (kein externes Programm nötig)
-----------------------------------------------------
Dieses Modul kommuniziert direkt über USB mit der Kamera via PTP
(Picture Transfer Protocol). Weder DigiCamControl noch Sony Imaging Edge
Remote werden benötigt.

Einmalige Windows-Einrichtung (≈ 5 Minuten):
  1. Zadig herunterladen (https://zadig.akeo.ie/) — kostenlos, kein Install.
  2. Kamera einschalten und auf PC Remote (Fernaufnahme) stellen:
     Kamera-Menü → Einrichtung → USB-Verbindung → PC-Fernsteuerung.
  3. Kamera per USB verbinden.
  4. Zadig: Options → List All Devices → Sony-Kamera auswählen →
     rechts "WinUSB" wählen → "Replace Driver".
  5. Fertig. Sony Imaging Edge Remote funktioniert danach nicht mehr
     (gewollt — qudi übernimmt die Verbindung direkt).
  Zurück zum Original-Treiber: Geräte-Manager → Kamera → Treiber
  aktualisieren → automatisch suchen.

Abhängigkeiten:
  pip install ptpy pyusb libusb-package Pillow numpy

Software-ROI
------------
get_acquired_data() gibt immer nur den konfigurierten Ausschnitt zurück.
Der USB-Download lädt stets das volle Bild — die Zeitersparnis entsteht
beim späteren Fiji-Laden, da eine kleinere Datei geschrieben wird.

mypy --strict notes
-------------------
  - ``class SonyAlphaDslr(CameraInterface):  # type: ignore[misc]``
    Subclassing Any (CameraInterface hat keine Stubs).
  - ptpy-Rückgabewerte sind Any; kein weiterer Suppression-Kommentar nötig.
"""

__all__ = ['SonyAlphaDslr']

import atexit
import io
import struct
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import numpy.typing as npt
from PIL import Image

from qudi.core.configoption import ConfigOption
from qudi.util.mutex import Mutex
from qudi.interface.camera_interface import CameraInterface

# ---------------------------------------------------------------------------
# PTP / MTP standard property codes
# ---------------------------------------------------------------------------
_PROP_FOCUS_MODE:      int = 0x500C   # UINT16  1=Manual 2=AF-S 3=AF-C 4=AF-A
_PROP_WHITE_BALANCE:   int = 0x5005   # UINT16  see _WB_MODES below
_PROP_IMAGE_SIZE:      int = 0x5003   # String  "6000x4000" etc.
_PROP_COMPRESSION:     int = 0x5004   # UINT8   2=ExtraFine 4=Fine 8=Standard
_PROP_PROGRAM_MODE:    int = 0x500E   # UINT16  1=Manual 2=Auto 3=Av 4=Tv
_PROP_EXPOSURE_TIME:   int = 0x500D   # UINT32  1/10 000 s units
_PROP_EXPOSURE_INDEX:  int = 0x5013   # UINT16  ISO value directly

# Sony vendor-specific property codes
# TODO: verify these codes on real hardware by reading GetDevicePropDesc for
#       all properties listed in GetDeviceInfo and matching by name.
_PROP_SONY_COLOR_TEMP: int = 0xD212   # UINT16  Kelvin (approx.; unconfirmed)
_PROP_SONY_LONG_EXP_NR: int = 0xD21C  # UINT8   0=off 1=on   (approx.; unconfirmed)

# ---------------------------------------------------------------------------
# Value maps
# ---------------------------------------------------------------------------

_PROGRAM_MODE: Dict[str, int] = {
    'manual':    1,
    'auto':      2,
    'aperture':  3,   # Av
    'shutter':   4,   # Tv
}

_FOCUS_MODE: Dict[str, int] = {
    'manual': 1,
    'af_s':   2,
    'af_c':   3,
    'af_a':   4,
}

_WB_MODES: Dict[str, int] = {
    'manual':      1,
    'auto':        2,
    'daylight':    4,
    'fluorescent': 5,
    'tungsten':    6,
    'kelvin':      32784,
}
_WB_MODES_INV: Dict[int, str] = {v: k for k, v in _WB_MODES.items()}

_IMAGE_SIZES: Dict[str, str] = {
    'L': '6000x4000',   # 24 MP — full sensor
    'M': '3936x2624',   # 10 MP
    'S': '2976x1984',   #  6 MP
}
_IMAGE_SIZES_INV: Dict[str, str] = {v: k for k, v in _IMAGE_SIZES.items()}

_JPEG_QUALITY: Dict[str, int] = {
    'extra_fine': 2,
    'fine':       4,
    'standard':   8,
}
_JPEG_QUALITY_INV: Dict[int, str] = {v: k for k, v in _JPEG_QUALITY.items()}

# ---------------------------------------------------------------------------
# PTP value packers — ptpy without "the knowledge" passes value_payload raw
# to send(), which calls len() on it. Values must therefore be pre-packed as
# bytes in the correct PTP wire format (little-endian).
# ---------------------------------------------------------------------------
def _u8(v: int) -> bytes:  return struct.pack('B', int(v))
def _u16(v: int) -> bytes: return struct.pack('<H', int(v))
def _u32(v: int) -> bytes: return struct.pack('<I', int(v))
def _ptp_str(s: str) -> bytes:
    """Encode a Python str as a PTP string: uint8 length + UTF-16LE + null."""
    encoded = (s + '\x00').encode('utf-16-le')
    return struct.pack('B', len(s) + 1) + encoded

# ---------------------------------------------------------------------------
# Shutter-speed helpers
# ---------------------------------------------------------------------------

_SHUTTER_TABLE: List[Tuple[float, int]] = [
    (30.0,    300_000), (25.0, 250_000), (20.0, 200_000), (15.0, 150_000),
    (13.0,    130_000), (10.0, 100_000), ( 8.0,  80_000), ( 6.0,  60_000),
    ( 5.0,     50_000), ( 4.0,  40_000), ( 3.2,  32_000), ( 2.5,  25_000),
    ( 2.0,     20_000), ( 1.6,  16_000), ( 1.3,  13_000), ( 1.0,  10_000),
    ( 0.8,      8_000), ( 0.6,   6_000), ( 0.5,   5_000), ( 0.4,   4_000),
    ( 1/3,      3_333), ( 0.25,  2_500), ( 0.2,   2_000), ( 1/6,   1_667),
    ( 0.125,    1_250), ( 0.1,   1_000), ( 1/13,    769), ( 1/15,    667),
    ( 0.05,       500), ( 0.04,    400), ( 1/30,    333), ( 0.025,   250),
    ( 0.02,       200), ( 1/60,    167), ( 1/80,    125), ( 0.01,    100),
    ( 1/125,       80), ( 1/160,    63), ( 0.005,    50), ( 0.004,    40),
    ( 1/320,       31), ( 0.0025,   25), ( 0.002,    20), ( 1/640,    16),
    ( 0.00125,     13), ( 0.001,    10), ( 1/1250,    8), ( 1/1600,    6),
    ( 0.0005,       5), ( 1/2500,    4), ( 1/3200,    3), ( 1/4000,    3),
]

_ISO_VALUES: List[int] = [100, 200, 400, 800, 1600, 3200, 6400, 12800, 16000, 25600]

_COLOR_TEMP_MIN: int = 2500
_COLOR_TEMP_MAX: int = 9900
_COLOR_TEMP_STEP: int = 100   # Sony rounds to nearest 100 K


def _sec_to_ptp(seconds: float) -> int:
    return min(_SHUTTER_TABLE, key=lambda x: abs(x[0] - seconds))[1]


def _ptp_to_sec(ptp_value: int) -> float:
    return ptp_value / 10_000.0


def _snap_iso(iso: int) -> int:
    return min(_ISO_VALUES, key=lambda x: abs(x - iso))


def _snap_color_temp(kelvin: int) -> int:
    """Round to nearest 100 K and clamp to Sony's supported range."""
    rounded = round(kelvin / _COLOR_TEMP_STEP) * _COLOR_TEMP_STEP
    return max(_COLOR_TEMP_MIN, min(_COLOR_TEMP_MAX, rounded))


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------


class SonyAlphaDslr(CameraInterface):  # type: ignore[misc]
    """qudi hardware module for Sony Alpha DSLR/SLT cameras — direct USB/PTP.

    Communicates directly with the camera over USB using the PTP protocol
    (python-ptpy + pyusb + libusb). No external software runs in the background.

    Precondition: install WinUSB driver once via Zadig (see module docstring).

    Example config for copy-paste:

    sony_alpha:
        module.Class: 'camera.sony_alpha_dslr.SonyAlphaDslr'
        options:
            # --- acquisition ---
            default_exposure: 1.0         # shutter speed in seconds
            default_iso: 400              # ISO value
            capture_timeout: 30.0         # seconds to wait for image download

            # --- image format ---
            image_size: 'L'               # 'L' (24 MP) / 'M' (10 MP) / 'S' (6 MP)
            jpeg_quality: 'fine'          # 'extra_fine' / 'fine' / 'standard'
            image_channel: 'green'        # 'red' / 'green' / 'blue' / 'luminance'

            # --- camera modes (applied on activate) ---
            force_manual_mode: True       # force M mode (recommended)
            focus_mode: 'manual'          # 'manual' / 'af_s' / 'af_c'
            long_exp_nr: False            # long-exposure noise reduction
            white_balance: 'auto'         # 'auto'/'daylight'/'fluorescent'/
                                          # 'tungsten'/'kelvin'
            color_temperature: 5500       # Kelvin (2500-9900), used when
                                          # white_balance = 'kelvin'

            # --- software ROI (applied after download, saves Fiji load time) ---
            # roi: [x, y, width, height]  # pixel coordinates on full sensor
            # roi: null                   # null = full image (default)
    """

    # ── ConfigOptions ──────────────────────────────────────────────────────
    # Acquisition
    _default_exposure: float  = ConfigOption('default_exposure', default=1.0,    missing='nothing')
    _default_iso: int         = ConfigOption('default_iso',      default=400,     missing='nothing')
    _capture_timeout: float   = ConfigOption('capture_timeout',  default=30.0,    missing='nothing')

    # Image format
    _image_size_cfg: str      = ConfigOption('image_size',       default='L',     missing='nothing')
    _jpeg_quality_cfg: str    = ConfigOption('jpeg_quality',     default='fine',  missing='nothing')
    _image_channel: str       = ConfigOption('image_channel',    default='green', missing='nothing')

    # Camera modes
    _force_manual_mode: bool  = ConfigOption('force_manual_mode', default=True,   missing='nothing')
    _focus_mode_cfg: str      = ConfigOption('focus_mode',        default='manual', missing='nothing')
    _long_exp_nr: bool        = ConfigOption('long_exp_nr',       default=False,   missing='nothing')
    _white_balance_cfg: str   = ConfigOption('white_balance',     default='auto',  missing='nothing')
    _color_temp_cfg: int      = ConfigOption('color_temperature', default=5500,    missing='nothing')

    # Software ROI  [x, y, width, height] or None
    _roi_cfg: Optional[List[int]] = ConfigOption('roi', default=None, missing='nothing')

    # ── __init__ ──────────────────────────────────────────────────────────

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.lock: Mutex = Mutex()

        self._camera:    Any  = None
        self._transport: Any  = None
        self._session_open: bool = False

        # Cached settings
        self._exposure: float = 1.0
        self._iso:      int   = 400
        self._wb:       str   = 'auto'
        self._color_temp: int = 5500
        self._img_size: str   = 'L'
        self._jpeg_q:   str   = 'fine'
        self._focus:    str   = 'manual'

        # State
        self._acquiring:      bool = False
        self._stop_requested: bool = False
        self._last_image:  Optional[npt.NDArray[np.float32]] = None
        self._sensor_size: Tuple[int, int] = (6000, 4000)  # (width, height)

        # ROI: (x, y, w, h) or None
        self._roi: Optional[Tuple[int, int, int, int]] = None

    # ── Lifecycle ──────────────────────────────────────────────────────────

    def on_activate(self) -> None:
        """Open USB/PTP connection and apply all configured defaults."""

        # The ILCA-77M2 cannot re-open a PTP session after _shutdown() without
        # a physical USB reconnect. Reuse the existing session if still alive.
        if self._camera is not None and self._session_open:
            self.log.info('SonyAlpha: reusing existing PTP session')
        else:
            self._connect_usb()

        # Parse ROI from config (always, in case config changed)
        if self._roi_cfg is not None:
            if len(self._roi_cfg) == 4:
                self._roi = (
                    int(self._roi_cfg[0]), int(self._roi_cfg[1]),
                    int(self._roi_cfg[2]), int(self._roi_cfg[3]),
                )
            else:
                self.log.warning(
                    f'SonyAlpha: roi must be [x,y,w,h] — ignoring {self._roi_cfg}'
                )

        # Apply all settings in a safe order.
        # set_program_mode writes to a read-only PTP property on the ILCA-77M2
        # (mode dial is hardware-only) and causes a USB STALL ([Errno 32]) that
        # blocks the pipe for all subsequent commands. _clear_usb_halt() resets
        # the endpoint so the remaining settings go through.
        if self._force_manual_mode:
            self.set_program_mode('manual')
            self._clear_usb_halt()
        self.set_focus_mode(self._focus_mode_cfg)
        self.set_image_size(self._image_size_cfg)
        self.set_jpeg_quality(self._jpeg_quality_cfg)
        self.set_white_balance(self._white_balance_cfg)
        if self._white_balance_cfg == 'kelvin':
            self.set_color_temperature(self._color_temp_cfg)
        self.set_long_exp_nr(self._long_exp_nr)
        self.set_exposure(self._default_exposure)
        self.set_gain(float(self._default_iso))

        self.log.debug(
            f'SonyAlpha ready — size={self._img_size} '
            f'jpeg={self._jpeg_q} wb={self._wb} '
            f'exp={self._exposure:.3f}s ISO={self._iso} '
            f'roi={self._roi}'
        )

    def _connect_usb(self) -> None:
        """Establish USB/PTP connection from scratch (first activate only)."""
        try:
            # construct 2.8.8 (required by ptpy) uses collections.Sequence
            # and collections.Callable which were removed in Python 3.10.
            # Patch them back before any ptpy/construct code runs.
            import collections, collections.abc, logging
            for _name in ('Sequence', 'Callable', 'Mapping', 'MutableMapping',
                          'Iterable', 'Iterator', 'MutableSequence'):
                if not hasattr(collections, _name):
                    setattr(collections, _name, getattr(collections.abc, _name))
            # Suppress ptpy's event-polling timeout spam — it runs a background
            # thread that logs [Errno 10060] on every USB interrupt-endpoint
            # timeout, which floods the qudi log with hundreds of lines.
            # Must silence the specific child logger AND disable propagation so
            # qudi's root logger doesn't catch the messages either.
            for _lg in ('ptpy', 'ptpy.transports.usb', 'ptpy.transports.ip'):
                _l = logging.getLogger(_lg)
                _l.setLevel(logging.CRITICAL)
                _l.propagate = False
            from ptpy import USB, ptpy_factory
        except ImportError as exc:
            raise RuntimeError(
                'python-ptpy is not installed. '
                'Run: pip install ptpy pyusb libusb-package'
            ) from exc

        try:
            import usb.core
            # Find Sony camera directly by vendor ID (0x054C) to avoid
            # iterating over all USB devices — other devices (e.g. frame
            # grabbers) can throw [Errno 2] when their descriptors are read,
            # which crashes ptpy's blind USB enumeration before it reaches
            # the Sony camera.
            sony_device = usb.core.find(idVendor=0x054C)
            if sony_device is None:
                raise RuntimeError(
                    'No Sony USB device found (VID 054C). '
                    'Is the camera ON and connected?'
                )
            PTPy = ptpy_factory(USB)
            self._camera = PTPy(device=sony_device)
        except Exception as exc:
            raise RuntimeError(
                'Cannot open USB connection to Sony camera.\n'
                '  1. Camera must be ON and in "PC Remote" mode.\n'
                '  2. WinUSB driver must be installed via Zadig.\n'
                '  3. No other software may be connected to the camera.\n'
                f'Original error: {exc}'
            ) from exc

        # open_session() sometimes times out on the first attempt —
        # retry up to 3 times with a short delay.
        _last_exc = None
        for _attempt in range(3):
            try:
                self._camera.open_session()
                self._session_open = True
                break
            except Exception as exc:
                _last_exc = exc
                if _attempt < 2:
                    self.log.warning(
                        f'SonyAlpha: open_session attempt {_attempt + 1} failed, retrying...'
                    )
                    time.sleep(1.5)
        if not self._session_open:
            raise RuntimeError(
                f'USB connected but PTP session failed after 3 attempts: {_last_exc}\n'
                'Try replugging the USB cable and activating again.'
            ) from _last_exc

        info = self._camera.get_device_info()
        self.log.info(
            f'SonyAlpha connected: {getattr(info, "Manufacturer", "?")} '
            f'{getattr(info, "Model", "?")}'
        )

        # Register a clean shutdown so the camera gets a proper close_session()
        # when Python exits. Without this the camera retains session state and
        # rejects open_session() on the next qudi start.
        if not getattr(self, '_atexit_registered', False):
            atexit.register(self._close_session_on_exit)
            self._atexit_registered = True

    def on_deactivate(self) -> None:
        """Suspend camera use without closing the PTP session.

        The ILCA-77M2 cannot re-open a PTP session after close_session() /
        _shutdown() without a physical USB reconnect, so we keep the session
        alive and reuse it on the next on_activate(). Resources are released
        when qudi exits (Python GC / process end).
        """
        self._acquiring = False
        self._stop_requested = False
        self._last_image = None

    # ── CameraInterface — mandatory ────────────────────────────────────────

    def get_name(self) -> str:
        return 'Sony Alpha DSLR (direct USB/PTP)'

    def get_size(self) -> Tuple[int, int]:
        """Return the output image size in pixels (width, height).

        If a ROI is set, returns the ROI size; otherwise the sensor size.
        """
        if self._roi is not None:
            _, _, w, h = self._roi
            return w, h
        return self._sensor_size

    def support_live_acquisition(self) -> bool:
        # TODO: add Sony vendor-command live-view support
        return False

    def start_live_acquisition(self) -> bool:
        self.log.warning('SonyAlpha: live-view not yet implemented in USB mode.')
        return False

    def start_single_acquisition(self) -> bool:
        """Trigger one capture and download the JPEG.

        @return bool: True on success
        """
        with self.lock:
            self._acquiring = True
            self._stop_requested = False
            try:
                image = self._ptp_capture_and_read()
                if image is None:
                    return False
                self._last_image = image
                return True
            except Exception as exc:
                self.log.error(f'SonyAlpha: capture error: {exc}')
                return False
            finally:
                self._acquiring = False

    def stop_acquisition(self) -> bool:
        """Request the current acquisition (if any) to abort.

        Returns immediately; the polling loop in _ptp_capture_and_read picks
        up the request on its next iteration (within ~50 ms).
        """
        self._stop_requested = True
        return True

    def get_acquired_data(self) -> npt.NDArray[np.float32]:
        """Return last image as 2-D float32 grayscale array.

        If a ROI is configured the returned array is the cropped region only.
        Zeros are returned if no image has been captured yet.
        """
        if self._last_image is None:
            self.log.warning('SonyAlpha: no image captured yet')
            w, h = self.get_size()
            return np.zeros((h, w), dtype=np.float32)
        return self._last_image

    def set_exposure(self, exposure: float) -> float:
        """Set shutter speed (snaps to nearest standard value).

        @param float exposure: desired exposure in seconds
        @return float: actually set exposure in seconds
        """
        ptp_val = _sec_to_ptp(exposure)
        try:
            self._camera.set_device_prop_value(_PROP_EXPOSURE_TIME, _u32(ptp_val))
            self._exposure = _ptp_to_sec(ptp_val)
            self.log.debug(f'SonyAlpha: shutter → {self._exposure:.4f} s')
        except Exception as exc:
            self.log.error(f'SonyAlpha: set_exposure failed: {exc}')
        return self._exposure

    def get_exposure(self) -> float:
        try:
            raw = self._camera.get_device_prop_value(_PROP_EXPOSURE_TIME)
            self._exposure = _ptp_to_sec(int(raw))
        except Exception as exc:
            self.log.error(f'SonyAlpha: get_exposure failed: {exc}')
        return self._exposure

    def set_gain(self, gain: float) -> float:
        """Set ISO (snaps to nearest supported value).

        @param float gain: desired ISO
        @return float: actually set ISO
        """
        iso = _snap_iso(int(gain))
        try:
            self._camera.set_device_prop_value(_PROP_EXPOSURE_INDEX, _u16(iso))
            self._iso = iso
            self.log.debug(f'SonyAlpha: ISO → {iso}')
        except Exception as exc:
            self.log.error(f'SonyAlpha: set_gain failed: {exc}')
        return float(self._iso)

    def get_gain(self) -> float:
        try:
            raw = self._camera.get_device_prop_value(_PROP_EXPOSURE_INDEX)
            self._iso = int(raw)
        except Exception as exc:
            self.log.error(f'SonyAlpha: get_gain failed: {exc}')
        return float(self._iso)

    def get_ready_state(self) -> bool:
        return not self._acquiring

    # ── Extra methods — camera modes ───────────────────────────────────────

    def set_program_mode(self, mode: str) -> str:
        """Set the exposure program mode.

        @param str mode: 'manual', 'auto', 'aperture', 'shutter'
        @return str: mode name actually set
        """
        if mode not in _PROGRAM_MODE:
            raise ValueError(
                f'SonyAlpha: unknown program mode {mode!r}. '
                f'Valid: {list(_PROGRAM_MODE)}'
            )
        try:
            self._camera.set_device_prop_value(
                _PROP_PROGRAM_MODE, _u16(_PROGRAM_MODE[mode])
            )
            self.log.debug(f'SonyAlpha: program mode → {mode}')
        except Exception as exc:
            self.log.error(f'SonyAlpha: set_program_mode failed: {exc}')
        return mode

    def set_focus_mode(self, mode: str) -> str:
        """Set focus mode.

        @param str mode: 'manual', 'af_s', 'af_c', 'af_a'
        @return str: mode name actually set
        """
        if mode not in _FOCUS_MODE:
            raise ValueError(
                f'SonyAlpha: unknown focus mode {mode!r}. '
                f'Valid: {list(_FOCUS_MODE)}'
            )
        try:
            self._camera.set_device_prop_value(
                _PROP_FOCUS_MODE, _u16(_FOCUS_MODE[mode])
            )
            self._focus = mode
            self.log.debug(f'SonyAlpha: focus mode → {mode}')
        except Exception as exc:
            self.log.error(f'SonyAlpha: set_focus_mode failed: {exc}')
        return self._focus

    def set_long_exp_nr(self, enabled: bool) -> bool:
        """Enable or disable long-exposure noise reduction.

        Sony performs a dark-frame subtraction after each long exposure,
        doubling the effective acquisition time. For scientific measurements
        this should be disabled (enabled=False).

        NOTE: uses an unconfirmed Sony vendor property code (_PROP_SONY_LONG_EXP_NR).
        Verify on real hardware and update the constant if the command fails.

        @param bool enabled: True = NR on, False = NR off
        @return bool: requested state
        """
        try:
            self._camera.set_device_prop_value(
                _PROP_SONY_LONG_EXP_NR, _u8(int(enabled))
            )
            self.log.debug(f'SonyAlpha: long-exp NR → {enabled}')
        except Exception as exc:
            self.log.warning(
                f'SonyAlpha: set_long_exp_nr failed (vendor property code '
                f'0x{_PROP_SONY_LONG_EXP_NR:04X} may need verification): {exc}'
            )
        return enabled

    # ── Extra methods — image format ───────────────────────────────────────

    def set_image_size(self, size: str) -> str:
        """Set camera image resolution.

        Smaller sizes reduce USB transfer time and Fiji load time.

        @param str size: 'L' (24 MP / 6000×4000),
                         'M' (10 MP / 3936×2624),
                         'S' ( 6 MP / 2976×1984)
        @return str: size key actually set
        """
        if size not in _IMAGE_SIZES:
            raise ValueError(
                f'SonyAlpha: unknown image size {size!r}. '
                f'Valid: {list(_IMAGE_SIZES)}'
            )
        ptp_str = _IMAGE_SIZES[size]
        try:
            self._camera.set_device_prop_value(_PROP_IMAGE_SIZE, _ptp_str(ptp_str))
            self._img_size = size
            # Update sensor size for get_size()
            parts = ptp_str.split('x')
            self._sensor_size = (int(parts[0]), int(parts[1]))
            self.log.debug(f'SonyAlpha: image size → {size} ({ptp_str})')
        except Exception as exc:
            self.log.error(f'SonyAlpha: set_image_size failed: {exc}')
        return self._img_size

    def get_image_size(self) -> str:
        """Read current image size from camera.

        @return str: 'L', 'M', or 'S' (or raw PTP string if unrecognised)
        """
        try:
            raw = str(self._camera.get_device_prop_value(_PROP_IMAGE_SIZE))
            self._img_size = _IMAGE_SIZES_INV.get(raw, raw)
        except Exception as exc:
            self.log.error(f'SonyAlpha: get_image_size failed: {exc}')
        return self._img_size

    def set_jpeg_quality(self, quality: str) -> str:
        """Set JPEG compression quality.

        @param str quality: 'extra_fine', 'fine', 'standard'
        @return str: quality key actually set
        """
        if quality not in _JPEG_QUALITY:
            raise ValueError(
                f'SonyAlpha: unknown JPEG quality {quality!r}. '
                f'Valid: {list(_JPEG_QUALITY)}'
            )
        try:
            self._camera.set_device_prop_value(
                _PROP_COMPRESSION, _u8(_JPEG_QUALITY[quality])
            )
            self._jpeg_q = quality
            self.log.debug(f'SonyAlpha: JPEG quality → {quality}')
        except Exception as exc:
            self.log.error(f'SonyAlpha: set_jpeg_quality failed: {exc}')
        return self._jpeg_q

    # ── Extra methods — white balance / colour temperature ─────────────────

    def set_white_balance(self, mode: str) -> str:
        """Set white balance mode.

        Use 'kelvin' together with set_color_temperature() for a specific
        colour temperature. 'manual' requires the grey-card WB to have been
        stored in the camera.

        @param str mode: 'auto', 'daylight', 'fluorescent',
                         'tungsten', 'kelvin', 'manual'
        @return str: mode actually set
        """
        if mode not in _WB_MODES:
            raise ValueError(
                f'SonyAlpha: unknown white-balance mode {mode!r}. '
                f'Valid: {list(_WB_MODES)}'
            )
        try:
            self._camera.set_device_prop_value(
                _PROP_WHITE_BALANCE, _u16(_WB_MODES[mode])
            )
            self._wb = mode
            self.log.debug(f'SonyAlpha: white balance → {mode}')
        except Exception as exc:
            self.log.error(f'SonyAlpha: set_white_balance failed: {exc}')
        return self._wb

    def get_white_balance(self) -> str:
        """Read current white balance mode from camera.

        @return str: mode name (e.g. 'auto')
        """
        try:
            raw = int(self._camera.get_device_prop_value(_PROP_WHITE_BALANCE))
            self._wb = _WB_MODES_INV.get(raw, f'unknown({raw})')
        except Exception as exc:
            self.log.error(f'SonyAlpha: get_white_balance failed: {exc}')
        return self._wb

    def set_color_temperature(self, kelvin: int) -> int:
        """Set colour temperature in Kelvin (2500–9900 K, step 100 K).

        White balance must be set to 'kelvin' first.

        NOTE: uses an unconfirmed Sony vendor property code (_PROP_SONY_COLOR_TEMP).
        Verify on real hardware and update the constant if the command fails.

        @param int kelvin: desired colour temperature in K
        @return int: actually set value (rounded to nearest 100 K)
        """
        snapped = _snap_color_temp(kelvin)
        try:
            self._camera.set_device_prop_value(_PROP_SONY_COLOR_TEMP, _u16(snapped))
            self._color_temp = snapped
            self.log.debug(f'SonyAlpha: colour temperature → {snapped} K')
        except Exception as exc:
            self.log.warning(
                f'SonyAlpha: set_color_temperature failed (vendor property '
                f'0x{_PROP_SONY_COLOR_TEMP:04X} may need verification): {exc}'
            )
        return self._color_temp

    def get_color_temperature(self) -> int:
        """Read current colour temperature from camera (Kelvin).

        @return int: colour temperature in K
        """
        try:
            raw = int(self._camera.get_device_prop_value(_PROP_SONY_COLOR_TEMP))
            self._color_temp = raw
        except Exception as exc:
            self.log.error(f'SonyAlpha: get_color_temperature failed: {exc}')
        return self._color_temp

    # ── Extra methods — software ROI ───────────────────────────────────────

    def set_roi(self, x: int, y: int, width: int, height: int) -> None:
        """Define a software ROI applied to every acquired image.

        The full image is always downloaded from the camera (no speed gain
        there), but get_acquired_data() returns only this region — reducing
        array size and speeding up downstream tools (e.g. Fiji load time).

        Coordinates are in pixels relative to the top-left corner of the
        full sensor image at the currently selected image_size.

        @param int x:      left edge of ROI
        @param int y:      top edge of ROI
        @param int width:  ROI width in pixels
        @param int height: ROI height in pixels
        """
        sw, sh = self._sensor_size
        if x < 0 or y < 0 or width <= 0 or height <= 0:
            raise ValueError('SonyAlpha: ROI x, y must be ≥ 0 and width/height > 0')
        if x + width > sw or y + height > sh:
            raise ValueError(
                f'SonyAlpha: ROI [{x},{y},{width},{height}] exceeds '
                f'sensor size {sw}×{sh}'
            )
        self._roi = (x, y, width, height)
        self.log.debug(f'SonyAlpha: ROI set → x={x} y={y} w={width} h={height}')

    def get_roi(self) -> Optional[Tuple[int, int, int, int]]:
        """Return current ROI as (x, y, width, height), or None if not set."""
        return self._roi

    def clear_roi(self) -> None:
        """Remove the software ROI — get_acquired_data() returns the full image."""
        self._roi = None
        self.log.debug('SonyAlpha: ROI cleared')

    # ── Private: PTP capture ───────────────────────────────────────────────

    def _close_session_on_exit(self) -> None:
        """Properly close the PTP session when Python exits.

        Registered via atexit so the camera firmware gets a clean close_session()
        and is ready for open_session() on the next qudi start — no USB replug needed.
        """
        if self._camera is not None and self._session_open:
            try:
                self._camera.close_session()
            except Exception:
                pass
            try:
                self._camera._shutdown()
            except Exception:
                pass
            self._session_open = False

    def _clear_usb_halt(self) -> None:
        """Clear a USB STALL on all bulk endpoints of the Sony camera.

        A STALL ([Errno 32] Pipe error) halts the endpoint and causes all
        subsequent transfers to time out. This sends CLEAR_FEATURE(ENDPOINT_HALT)
        to reset the endpoint state without tearing down the PTP session.
        """
        try:
            import usb.core, usb.util
            device = usb.core.find(idVendor=0x054C)
            if device is None:
                return
            cfg = device.get_active_configuration()
            intf = cfg[(0, 0)]
            for ep in intf:
                if usb.util.endpoint_type(ep.bmAttributes) == usb.util.ENDPOINT_TYPE_BULK:
                    usb.util.clear_halt(device, ep)
            self.log.debug('SonyAlpha: USB bulk endpoint halts cleared')
        except Exception as exc:
            self.log.warning(f'SonyAlpha: clear_halt failed: {exc}')

    def _ptp_capture_and_read(self) -> Optional[npt.NDArray[np.float32]]:
        """Trigger shutter, wait for ObjectAdded event, download and convert image."""
        if self._camera is None:
            self.log.error('SonyAlpha: no active PTP session')
            return None

        self._camera.initiate_capture(storage_id=0, object_format=0)
        self.log.debug('SonyAlpha: shutter triggered')

        deadline = time.monotonic() + self._capture_timeout
        obj_handle: Optional[int] = None
        while time.monotonic() < deadline:
            if self._stop_requested:
                self.log.info('SonyAlpha: capture aborted by stop_acquisition()')
                return None
            evt = self._camera.event()
            if evt is None:
                time.sleep(0.05)
                continue
            if 'ObjectAdded' in str(getattr(evt, 'EventCode', '')):
                params = getattr(evt, 'Parameter', [])
                if params:
                    obj_handle = int(params[0])
                    break
                # Malformed ObjectAdded (no handle) — keep waiting for a valid one
                self.log.warning('SonyAlpha: ObjectAdded event with no handle, ignoring')
            time.sleep(0.05)

        if obj_handle is None:
            self.log.error(
                f'SonyAlpha: no image received within {self._capture_timeout:.1f} s'
            )
            return None

        self.log.debug(f'SonyAlpha: downloading handle 0x{obj_handle:08X}')
        try:
            obj = self._camera.get_object(obj_handle)
            jpeg_bytes: bytes = bytes(getattr(obj, 'Data', b''))
        except Exception as exc:
            self.log.error(f'SonyAlpha: download failed: {exc}')
            return None

        if not jpeg_bytes:
            self.log.error('SonyAlpha: downloaded image is empty')
            return None

        self.log.debug(f'SonyAlpha: {len(jpeg_bytes)} bytes downloaded')
        return self._jpeg_to_array(jpeg_bytes)

    # ── Private: image conversion ──────────────────────────────────────────

    def _jpeg_to_array(self, data: bytes) -> npt.NDArray[np.float32]:
        """Convert JPEG bytes → colour-channel selection → optional ROI crop.

        @param bytes data: raw JPEG bytes
        @return npt.NDArray[np.float32]: shape (height, width), values 0-255
        """
        with Image.open(io.BytesIO(data)) as pil_img:
            rgb = np.array(pil_img.convert('RGB'), dtype=np.float32)   # (H, W, 3)

        channel = self._image_channel.lower()
        if channel == 'red':
            img = rgb[:, :, 0]
        elif channel == 'green':
            img = rgb[:, :, 1]
        elif channel == 'blue':
            img = rgb[:, :, 2]
        else:  # luminance
            img = np.asarray(
                0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2],
                dtype=np.float32,
            )

        # Apply software ROI if set
        if self._roi is not None:
            x, y, w, h = self._roi
            img = img[y:y + h, x:x + w]

        # Update sensor size based on actual image dimensions (pre-crop)
        full_h, full_w = rgb.shape[:2]
        self._sensor_size = (full_w, full_h)

        return np.asarray(img, dtype=np.float32)
