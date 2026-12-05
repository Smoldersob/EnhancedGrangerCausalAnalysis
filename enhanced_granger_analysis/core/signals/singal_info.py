from enum import Enum


class ValueType(str, Enum):
    CONTINUOUS = "continuous"
    BINARY = "binary"
    CATEGORICAL = "categorical"
    ORDINAL = "ordinal"
    COUNT = "count"


class ProcessRole(str, Enum):
    PROCESS_VARIABLE = "process_variable"
    TERMINAL_OUTPUT = "terminal_output"
    REDUNDANT_MEASUREMENT = "redundant_measurement"
    VIRTUAL_MEASUREMENT = "virtual_measurement"
    SETPOINT = "setpoint"
    MANUAL_SETPOINT = "manual_setpoint"
    CONTROL_SIGNAL = "control_signal"
    MANIPULATED_VARIABLE = "manipulated_variable"
    CONTROL_ERROR = "control_error"
    CONTROLLED_VARIABLE = "controlled_variable"
    FAULT = "fault"
    DIAGNOSTIC_SIGNAL = "diagnostic_signal"
    RESIDUAL = "residual"
    DISTURBANCE = "disturbance"