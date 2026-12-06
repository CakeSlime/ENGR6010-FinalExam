# First lab session · sensor evidence only

Use the Linux machine, project environment and connection already used with the Go2. Keep a person with the remote at the robot. The following check reads sensors. Save the generated report and image even if an input fails.

From the group Go2 checkout, using the existing lab Python environment:

```bash
git rev-parse --short HEAD
cd Phase_2_Investigator
python scripts/real_check.py --link go2 --seconds 8
```

The reviewed script at group commit 4d90e6007fa69a5068cd7fdb954333cfaaca3a2e constructs Go2Link(control=False). It uses SDK2/DDS over Ethernet. A Wi-Fi-only setup needs its own verified reader. Preserve the existing working checkout and stop to inspect differences if the script is missing or materially changed.

Position two opaque colored panels at camera height with both visible. Measure marker dimensions, target-center separation and forward distances from the marked start. Record the planned standoff and actual camera resolution. Bring back the generated outputs/real_check/<timestamp>/report.json and frame.jpg, the Go2 variant, firmware, connection type and the Dell's nvidia-smi output. One still with the markers swapped helps distinguish color selection from a left/right preference. The real_check camera and LiDAR checks establish basic connectivity; verify distinct source timestamps, frames and measured command/odometry axes before motion.

The pilot software in this package only commands the simulator. The tested simulated range model traces 36 horizontal rays and interprets a miss as 4 m. A missing or stale hardware packet cannot be interpreted that way. Compare physical forward/yaw conventions and registered scan coverage before connecting any policy. Real hardware runs require independent stop, freshness, acceleration/velocity limits, clearance, watchdog and manual override tests. Retain original Unitree obstacle protection. Record external footage plus synchronized logs for each question after supervised commissioning.
