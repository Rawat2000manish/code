#!/usr/bin/env python3
"""
mmw_capture_to_csv.py

Standalone, production-friendly script to capture mmWave radar detections from the
Data serial port and append them into a CSV file.

Design goals (AIML-engineer style):
 - Single-responsibility functions
 - Type hints and dataclasses for clarity
 - Robust serial handling and buffer management
 - Clear logging (INFO / DEBUG)
 - Easy CLI: timestamped filenames, max frames, optional CLI port usage
 - Minimal assumptions about parser internals; uses same parser signature:
     parser_one_mmw_demo_output_packet(buffer: np.ndarray, length: int, debug: bool)
   which should be provided by extract_radar_data.py in the same folder.

Usage example:
    python3 mmw_capture_to_csv.py xwr68xx_profile.cfg --data-port COM4 --output detections.csv --debug
    python3 mmw_capture_to_csv.py xwr68xx_profile.cfg --data-port /dev/ttyACM1 --timestamped

Notes:
 - This script opens only the data serial port by default. If you want the script
   to send the configuration file lines to the CLI port before capture, pass
   --cli-port and --send-cfg-to-cli.
 - Do NOT run this script simultaneously with other processes that open the same serial port.
"""

from __future__ import annotations
import argparse
import csv
import time
import os
import logging
import sys
import dataclasses
from dataclasses import dataclass
from typing import Optional, Tuple, Dict, Any
import numpy as np
import serial
import struct

# Parser import: must exist in same folder or on PYTHONPATH.
# Keep same signature as your original scripts:
# parser_one_mmw_demo_output_packet(buffer, length, DEBUG)
from extract_radar_data import parser_one_mmw_demo_output_packet

# ---------------------------
# Constants & Types
# ---------------------------
MAX_BUFFER_SIZE: int = 2 ** 15
MAGIC_WORD: bytes = bytes([2, 1, 4, 3, 6, 5, 8, 7])  # for easier bytes handling
WORD_FACTORS = [1, 2**8, 2**16, 2**24]  # legacy support for numpy matmul if needed

CSV_HEADER = [
    "timestamp_epoch",
    "frame_idx",
    "obj_idx",
    "x_m",
    "y_m",
    "z_m",
    "range_m",
    "velocity_mps",
    "snr",
    "noise"
]

# ---------------------------
# Dataclasses
# ---------------------------
@dataclass
class CaptureConfig:
    cfg_path: str
    data_port: str
    cli_port: Optional[str] = None
    send_cfg_to_cli: bool = False
    data_baud: int = 921600
    cli_baud: int = 115200
    timeout_s: float = 0.05
    output: str = "mmw_detections.csv"
    timestamped: bool = False
    max_frames: Optional[int] = None
    debug: bool = False


# ---------------------------
# Logging helper
# ---------------------------
def setup_logging(debug: bool) -> None:
    level = logging.DEBUG if debug else logging.INFO
    fmt = "%(asctime)s [%(levelname)s] %(message)s"
    logging.basicConfig(level=level, format=fmt, stream=sys.stdout)


# ---------------------------
# Config file parsing (minimal & robust)
# ---------------------------
def parse_config_file_minimal(cfg_path: str) -> Dict[str, Any]:
    """
    Read only the fields we might need / validate. Return a dict for future use.
    This function is forgiving: it returns None values if fields are missing.
    """
    fields = {
        "startFreq": None,
        "idleTime": None,
        "rampEndTime": None,
        "freqSlopeConst": None,
        "numAdcSamples": None,
        "digOutSampleRate": None,
        "chirpStartIdx": None,
        "chirpEndIdx": None,
        "numLoops": None
    }
    try:
        with open(cfg_path, "r") as fh:
            for raw in fh:
                line = raw.strip()
                if not line or line.startswith("%"):
                    continue
                parts = line.split()
                if parts[0] == "profileCfg":
                    try:
                        fields["startFreq"] = int(float(parts[2]))
                        fields["idleTime"] = int(parts[3])
                        fields["rampEndTime"] = float(parts[5])
                        fields["freqSlopeConst"] = float(parts[8])
                        fields["numAdcSamples"] = int(parts[10])
                        fields["digOutSampleRate"] = int(parts[11])
                    except Exception:
                        logging.debug("profileCfg parse partial/failure, continuing", exc_info=True)
                elif parts[0] == "frameCfg":
                    try:
                        fields["chirpStartIdx"] = int(parts[1])
                        fields["chirpEndIdx"] = int(parts[2])
                        fields["numLoops"] = int(parts[3])
                    except Exception:
                        logging.debug("frameCfg parse partial/failure, continuing", exc_info=True)
    except FileNotFoundError:
        logging.error("Config file not found: %s", cfg_path)
        raise
    return fields


# ---------------------------
# Serial helpers
# ---------------------------
class SerialPort:
    """Context-manageable serial port wrapper with safe open/close."""
    def __init__(self, port: str, baud: int, timeout: float):
        self.port = port
        self.baud = baud
        self.timeout = timeout
        self._ser: Optional[serial.Serial] = None

    def __enter__(self) -> serial.Serial:
        try:
            self._ser = serial.Serial(port=self.port, baudrate=self.baud, timeout=self.timeout)
            logging.info("Opened serial port %s @ %d", self.port, self.baud)
            return self._ser
        except Exception as e:
            logging.error("Failed to open serial port %s: %s", self.port, e)
            raise

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        try:
            if self._ser and self._ser.is_open:
                self._ser.close()
                logging.info("Closed serial port %s", self.port)
        except Exception:
            logging.debug("Exception while closing serial port", exc_info=True)


# ---------------------------
# Buffer & parsing
# ---------------------------
def append_to_buffer(byte_buffer: np.ndarray, byte_buffer_len: int, new_bytes: bytes) -> int:
    """
    Append new_bytes to the shared numpy byte_buffer. Return new buffer length.
    If append would overflow, reset buffer to zero-length to avoid corruption.
    """
    chunk = np.frombuffer(new_bytes, dtype=np.uint8)
    chunk_len = chunk.size
    if byte_buffer_len + chunk_len > byte_buffer.size:
        logging.warning("Byte buffer overflow imminent: reset buffer to avoid corruption")
        byte_buffer_len = 0
        byte_buffer[:] = 0
    byte_buffer[byte_buffer_len:byte_buffer_len + chunk_len] = chunk
    byte_buffer_len += chunk_len
    return byte_buffer_len


def find_magic_indices(byte_buffer: np.ndarray, length: int) -> Tuple[int, ...]:
    """
    Return indices within byte_buffer[:length] where the first magic byte appears.
    Caller must verify full magic word matches.
    """
    if length <= 0:
        return tuple()
    valid = byte_buffer[:length]
    locs = np.where(valid == MAGIC_WORD[0])[0]
    return tuple(int(x) for x in locs)


def read_and_parse_one_packet(
    dataport: serial.Serial,
    byte_buffer: np.ndarray,
    byte_buffer_len: int,
    debug: bool = False
) -> Tuple[int, int, Dict[str, Any], int]:
    """
    Read available bytes from dataport, append to byte_buffer, try to parse ONE full packet.
    Returns: (dataOK_flag (0/1), frameNumber (0 if unknown), detObj_dict, updated_byte_buffer_len)
    detObj_dict structure matches previous scripts: keys 'numObj','x','y','z','range','v','snr','noise'
    """
    data_ok = 0
    frame_num = 0
    det_obj: Dict[str, Any] = {}

    # Non-blocking read of available bytes
    try:
        n_avail = dataport.in_waiting if hasattr(dataport, "in_waiting") else 0
    except Exception:
        n_avail = 0

    if n_avail <= 0:
        return data_ok, frame_num, det_obj, byte_buffer_len

    try:
        read_bytes = dataport.read(n_avail)
    except Exception as e:
        logging.debug("Dataport.read() failed: %s", e, exc_info=True)
        return data_ok, frame_num, det_obj, byte_buffer_len

    if not read_bytes:
        return data_ok, frame_num, det_obj, byte_buffer_len

    # append to buffer
    byte_buffer_len = append_to_buffer(byte_buffer, byte_buffer_len, read_bytes)

    # Need at least magic (8 bytes) + header bytes (we check >=16)
    if byte_buffer_len <= 16:
        return data_ok, frame_num, det_obj, byte_buffer_len

    # Find candidate magic starts
    possible_locs = find_magic_indices(byte_buffer, byte_buffer_len)
    start_idx_list = []
    for loc in possible_locs:
        if loc + 8 <= byte_buffer_len:
            # check full magic word match
            if np.array_equal(byte_buffer[loc:loc+8].tobytes(), MAGIC_WORD):
                start_idx_list.append(loc)

    if not start_idx_list:
        # no magic pattern found yet
        return data_ok, frame_num, det_obj, byte_buffer_len

    # If there is leading junk before first magic, drop it
    if start_idx_list[0] > 0:
        shift = start_idx_list[0]
        byte_buffer[:byte_buffer_len - shift] = byte_buffer[shift:byte_buffer_len]
        byte_buffer[byte_buffer_len - shift:] = 0
        byte_buffer_len -= shift
        if byte_buffer_len < 0:
            byte_buffer_len = 0

    # Re-check we have at least header bytes
    if byte_buffer_len < 16:
        return data_ok, frame_num, det_obj, byte_buffer_len

    # Total packet length located at offset 12..15 (little-endian uint32)
    # We'll compute using bytes to avoid reliance on WORD_FACTORS.
    try:
        # create a bytes object for those 4 bytes
        hdr_len_bytes = byte_buffer[12:16].tobytes()
        total_packet_len = int.from_bytes(hdr_len_bytes, byteorder='little', signed=False)
    except Exception:
        logging.debug("Failed to read total packet length from header", exc_info=True)
        return data_ok, frame_num, det_obj, byte_buffer_len

    if total_packet_len <= 0 or total_packet_len > byte_buffer_len:
        # Not enough bytes yet or invalid length
        return data_ok, frame_num, det_obj, byte_buffer_len

    # Copy contiguous packet slice (parser expects numpy array)
    packet_slice = np.copy(byte_buffer[:total_packet_len])

    # Call the provided parser (wrap to catch exceptions inside)
    try:
        ret = parser_one_mmw_demo_output_packet(packet_slice, total_packet_len, debug)
    except Exception as e:
        logging.warning("parser_one_mmw_demo_output_packet raised: %s", e, exc_info=True)
        ret = (-1,)  # treat as failure

    # Interpret parser return: original scripts expect a big tuple where index 0 is parser_result
    if not isinstance(ret, tuple) or len(ret) == 0:
        logging.debug("Unexpected parser return value; skipping packet")
        # shift 1 byte to avoid infinite loop
        byte_buffer[0] = 0
        byte_buffer_len -= 1
        return data_ok, frame_num, det_obj, byte_buffer_len

    parser_result = int(ret[0])
    if parser_result != 0:
        logging.debug("Parser reported error code %d", parser_result)
        # remove the first byte to avoid infinite loop
        byte_buffer[0] = 0
        byte_buffer_len -= 1
        return data_ok, frame_num, det_obj, byte_buffer_len

    # Unpack expected outputs based on previous contract:
    # (parser_result, headerStartIndex, totalPacketNumBytes, numDetObj, numTlv, subFrameNumber,
    #  detectedX_array, detectedY_array, detectedZ_array, detectedV_array, detectedRange_array,
    #  detectedAzimuth_array, detectedElevation_array, detectedSNR_array, detectedNoise_array)
    try:
        (_, header_start_index, total_packet_num_bytes, num_det_obj, num_tlv, subframe_number,
         detectedX_array, detectedY_array, detectedZ_array, detectedV_array, detectedRange_array,
         detectedAzimuth_array, detectedElevation_array, detectedSNR_array, detectedNoise_array) = ret
    except Exception:
        logging.exception("Unexpected parser tuple layout")
        # shift to avoid infinite loop
        byte_buffer[0] = 0
        byte_buffer_len -= 1
        return data_ok, frame_num, det_obj, byte_buffer_len

    # Build det_obj mapping and coerce to numpy arrays (float)
    try:
        det_obj = {
            "numObj": int(num_det_obj),
            "x": np.array(detectedX_array, dtype=float) if detectedX_array is not None else np.array([], dtype=float),
            "y": np.array(detectedY_array, dtype=float) if detectedY_array is not None else np.array([], dtype=float),
            "z": np.array(detectedZ_array, dtype=float) if detectedZ_array is not None else np.array([], dtype=float),
            "range": np.array(detectedRange_array, dtype=float) if detectedRange_array is not None else np.array([], dtype=float),
            "v": np.array(detectedV_array, dtype=float) if detectedV_array is not None else np.array([], dtype=float),
            "snr": np.array(detectedSNR_array, dtype=float) if detectedSNR_array is not None else np.array([], dtype=float),
            "noise": np.array(detectedNoise_array, dtype=float) if detectedNoise_array is not None else np.array([], dtype=float)
        }
    except Exception:
        logging.exception("Error coercing parser outputs into numpy arrays")
        # shift the buffer and return failure
        byte_buffer[0] = 0
        byte_buffer_len -= 1
        return data_ok, frame_num, det_obj, byte_buffer_len

    data_ok = 1

    # Shift buffer by total_packet_num_bytes (if >0) else by total_packet_len
    shift_size = int(total_packet_num_bytes) if (isinstance(total_packet_num_bytes, int) and total_packet_num_bytes > 0) else total_packet_len
    if shift_size < byte_buffer_len:
        byte_buffer[:byte_buffer_len - shift_size] = byte_buffer[shift_size:byte_buffer_len]
        byte_buffer[byte_buffer_len - shift_size:] = 0
        byte_buffer_len -= shift_size
    else:
        byte_buffer_len = 0
        byte_buffer[:] = 0

    return data_ok, frame_num, det_obj, byte_buffer_len


# ---------------------------
# CSV helpers
# ---------------------------
def make_output_path(base: str, timestamped: bool) -> str:
    if not timestamped:
        return base
    base_root, base_ext = os.path.splitext(base)
    ts = time.strftime("%Y%m%d_%H%M%S")
    return f"{base_root}_{ts}{base_ext or '.csv'}"


def open_csv_writer(path: str):
    new_file = not os.path.exists(path) or os.path.getsize(path) == 0
    f = open(path, "a", newline="")
    writer = csv.writer(f)
    if new_file:
        writer.writerow(CSV_HEADER)
        f.flush()
    return f, writer


# ---------------------------
# Main capture loop
# ---------------------------
def capture_loop(cfg: CaptureConfig) -> None:
    setup_logging(cfg.debug)
    logging.info("Capture configuration: %s", dataclasses.asdict(cfg))

    # Validate config file minimal contents (non-fatal)
    try:
        cfg_fields = parse_config_file_minimal(cfg.cfg_path)
        logging.debug("Parsed cfg fields (minimal): %s", cfg_fields)
    except Exception as e:
        logging.error("Failed to read config file: %s", e)
        raise

    # Prepare output file path
    out_path = make_output_path(cfg.output, cfg.timestamped)
    csv_file, csv_writer = open_csv_writer(out_path)
    logging.info("Output CSV: %s", out_path)

    byte_buffer = np.zeros(MAX_BUFFER_SIZE, dtype=np.uint8)
    byte_buffer_len = 0
    frames_saved = 0
    global_frame_idx = 0

    # Open dataport (and optionally CLI port to send cfg)
    try:
        # Optionally send config lines to CLI port (if requested)
        if cfg.send_cfg_to_cli and cfg.cli_port:
            try:
                with SerialPort(cfg.cli_port, cfg.cli_baud, cfg.timeout_s) as cli_ser:
                    logging.info("Sending config file %s to CLI port %s", cfg.cfg_path, cfg.cli_port)
                    with open(cfg.cfg_path, "r") as f:
                        for ln in f:
                            line = ln.rstrip("\r\n")
                            if not line:
                                continue
                            try:
                                cli_ser.write((line + "\n").encode())
                            except Exception:
                                logging.exception("Failed to write cfg line to CLI")
                            time.sleep(0.005)
            except Exception:
                logging.exception("Failed to send config file to CLI (continuing without CLI)")

        # Open data port and start capture
        with SerialPort(cfg.data_port, cfg.data_baud, cfg.timeout_s) as data_ser:
            logging.info("Starting capture loop (press Ctrl+C to stop)...")
            while True:
                data_ok, frame_num, det_obj, byte_buffer_len = read_and_parse_one_packet(
                    data_ser, byte_buffer, byte_buffer_len, debug=cfg.debug
                )
                if data_ok and det_obj.get("numObj", 0) > 0:
                    nobj = int(det_obj["numObj"])
                    xs = det_obj.get("x", np.array([], dtype=float))
                    ys = det_obj.get("y", np.array([], dtype=float))
                    zs = det_obj.get("z", np.array([], dtype=float))
                    ranges = det_obj.get("range", np.array([], dtype=float))
                    vs = det_obj.get("v", np.array([], dtype=float))
                    snrs = det_obj.get("snr", np.array([], dtype=float))
                    noises = det_obj.get("noise", np.array([], dtype=float))

                    # Write each object as a CSV row
                    ts = time.time()
                    for i in range(nobj):
                        xi = float(xs[i]) if i < xs.size else 0.0
                        yi = float(ys[i]) if i < ys.size else 0.0
                        zi = float(zs[i]) if i < zs.size else 0.0
                        ri = float(ranges[i]) if i < ranges.size else 0.0
                        vi = float(vs[i]) if i < vs.size else 0.0
                        sni = float(snrs[i]) if i < snrs.size else 0.0
                        noi = float(noises[i]) if i < noises.size else 0.0
                        csv_writer.writerow([ts, global_frame_idx, i, xi, yi, zi, ri, vi, sni, noi])
                    csv_file.flush()
                    frames_saved += 1
                    global_frame_idx += 1

                    logging.info("Saved frame %d with %d objects", global_frame_idx - 1, nobj)

                    if cfg.max_frames is not None and frames_saved >= cfg.max_frames:
                        logging.info("Reached max_frames=%d; stopping capture.", cfg.max_frames)
                        break

                # avoid busy-looping
                time.sleep(0.002)

    except KeyboardInterrupt:
        logging.info("Capture interrupted by user (KeyboardInterrupt).")
    except Exception:
        logging.exception("Fatal error in capture loop")
        raise
    finally:
        try:
            csv_file.close()
            logging.info("CSV file closed: %s (frames saved: %d)", out_path, frames_saved)
        except Exception:
            logging.debug("Exception while closing CSV", exc_info=True)


# ---------------------------
# CLI
# ---------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Standalone mmWave capture -> CSV (non-intrusive).")
    p.add_argument("cfg", help="Configuration file (e.g., xwr68xx_profile.cfg)")
    p.add_argument("--data-port", required=True, help="Data serial port (e.g., COM4 or /dev/ttyACM1)")
    p.add_argument("--cli-port", default=None, help="CLI serial port (optional, used if --send-cfg-to-cli)")
    p.add_argument("--send-cfg-to-cli", action="store_true", help="Send config file lines to CLI before capture")
    p.add_argument("--output", "-o", default="mmw_detections.csv", help="CSV output file path")
    p.add_argument("--timestamped", action="store_true", help="Append timestamp to output filename")
    p.add_argument("--max-frames", type=int, default=None, help="Stop after saving this many frames")
    p.add_argument("--debug", action="store_true", help="Enable debug logging and parser debug=True")
    return p


def main_cli(argv=None):
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    cfg = CaptureConfig(
        cfg_path=args.cfg,
        data_port=args.data_port,
        cli_port=args.cli_port,
        send_cfg_to_cli=args.send_cfg_to_cli,
        data_baud=921600,
        cli_baud=115200,
        timeout_s=0.05,
        output=args.output,
        timestamped=args.timestamped,
        max_frames=args.max_frames,
        debug=args.debug
    )

    try:
        capture_loop(cfg)
    except Exception as e:
        logging.exception("Capture failed: %s", e)
        sys.exit(1)


if __name__ == "__main__":
    main_cli()
