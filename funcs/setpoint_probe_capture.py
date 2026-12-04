"""Compact, reproducible input capture for setpoint kernel validation."""
from pathlib import Path
import pickle
import numpy as np


def memory_snapshot():
    """Read current/peak worker RAM and host headroom using native Windows APIs."""
    import ctypes
    import ctypes.wintypes as wt
    class MemoryStatus(ctypes.Structure):
        _fields_=[('length',wt.DWORD),('load',wt.DWORD),
                  *[(name,ctypes.c_ulonglong) for name in ['total_phys','avail_phys','total_commit','avail_commit','total_virtual','avail_virtual','extended']]]
    class ProcessMemory(ctypes.Structure):
        _fields_=[('cb',wt.DWORD),('faults',wt.DWORD),
                  *[(name,ctypes.c_size_t) for name in ['peak_rss','rss','peak_paged_pool','paged_pool','peak_nonpaged_pool','nonpaged_pool','pagefile','peak_pagefile','private_commit']]]
    status=MemoryStatus();status.length=ctypes.sizeof(status)
    process=ProcessMemory();process.cb=ctypes.sizeof(process)
    kernel=ctypes.windll.kernel32;kernel.GetCurrentProcess.restype=wt.HANDLE
    psapi=ctypes.windll.psapi
    psapi.GetProcessMemoryInfo.argtypes=[wt.HANDLE,ctypes.POINTER(ProcessMemory),wt.DWORD]
    if not kernel.GlobalMemoryStatusEx(ctypes.byref(status)) or not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(),ctypes.byref(process),process.cb):
        raise ctypes.WinError()
    return {'rss_bytes':int(process.rss),'peak_rss_bytes':int(process.peak_rss),
            'private_commit_bytes':int(process.private_commit),
            'host_available_physical_bytes':int(status.avail_phys),
            'host_available_commit_bytes':int(status.avail_commit),
            'host_memory_load_percent':int(status.load)}


def save_fixture(path, prepared, usage, profile, heat, cool, gain, weights,
                 weather, volume, *, native_humidity=False, metadata=None):
    """Capture a single native household/room input for setpoint_probe.py.

    Call after weather_prepared and after constructing native gain/allocation
    weights. ``gain`` is annual internal-gain Wh, exactly the GridExperiment.call
    argument. Pass native targets before any calibrated temperature offset.
    weights accepts the original three or optional portable-cooling four columns.
    The probe checks original first-three weights against the legacy kernel.
    An existing fixture is retained so resumed workers cannot replace evidence.
    """
    path=Path(path)
    if path.exists():return path
    values={'prepared':prepared,
            'people':np.asarray(usage['people'],float)*(float(usage['n_px'])*(110*.55)),
            'profile':np.asarray(profile,float),'heat':np.asarray(heat,float),
            'cool':np.asarray(cool,float),'gains':float(np.asarray(gain).reshape(-1)[0]),
            'weights':np.asarray(weights,float),
            'humidity':np.asarray(weather.hourly_data['out_air_specific_humidity'],float),
            'pressure':np.asarray(weather.hourly_data['out_air_pressure'],float),
            'volume':float(volume),'native_humidity':bool(native_humidity),
            'metadata':metadata or {}}
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('xb') as stream:pickle.dump(values,stream,protocol=pickle.HIGHEST_PROTOCOL)
    return path
