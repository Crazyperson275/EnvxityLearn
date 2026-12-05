import os


# See LearnerConfig.disablePowerThrottling. Process-wide, no system setting changes
def disableWindowsPowerThrottling():
    if os.name != "nt":
        return
    import ctypes
    from ctypes import wintypes

    class PowerThrottlingState(ctypes.Structure):
        _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG), ("StateMask", wintypes.ULONG)]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    # ControlMask EXECUTION_SPEED (1) with StateMask 0: never throttle execution speed
    state = PowerThrottlingState(1, 1, 0)
    processPowerThrottling = 4
    if kernel32.SetProcessInformation(kernel32.GetCurrentProcess(), processPowerThrottling,
                                      ctypes.byref(state), ctypes.sizeof(state)):
        print("\tWindows power throttling disabled for this process")
    else:
        print(f"\tWARNING: couldn't disable Windows power throttling (error {ctypes.get_last_error()})")
