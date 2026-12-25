# Vitis HLS 2022.1 script for the INT8 conv engine.
# Run from this folder:   vitis_hls -f run_hls.tcl
# (Windows: open "Vitis HLS 2022.1 Command Prompt", cd into this folder, run the same command.)

open_project -reset conv_engine_prj
set_top conv_engine
add_files conv_engine.cpp
add_files conv_engine.h
add_files -tb tb_conv.cpp
add_files -tb testvectors

open_solution -reset solution1 -flow_target vivado
set_part xck26-sfvc784-2LV-c
create_clock -period 5 -name default
# 5 ns = 200 MHz target. If timing fails, change to -period 6.67 (150 MHz).

csim_design -argv "testvectors"
csynth_design
# cosim_design -argv "testvectors"     ;# RTL co-simulation: slow, optional
export_design -format ip_catalog -rtl verilog
exit
