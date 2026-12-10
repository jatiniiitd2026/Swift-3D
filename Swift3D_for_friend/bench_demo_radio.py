"""Read Crazyflie state and timing without a commander or parameter writes."""
import argparse
import csv
import queue
import sys
import time

import cflib.crtp
from cflib.crazyflie import Crazyflie
from cflib.crazyflie.log import LogConfig
from cflib.crazyflie.syncCrazyflie import SyncCrazyflie


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--uri", help="Exact URI discovered with CFclient or --scan")
    parser.add_argument("--scan", action="store_true")
    parser.add_argument("--seconds", type=float, default=15)
    args = parser.parse_args()
    cflib.crtp.init_drivers()
    if args.scan:
        print(cflib.crtp.scan_interfaces(address=0xE7E7E7E710))
        return
    if not args.uri or args.seconds <= 0:
        parser.error("Provide a discovered URI and a positive capture duration")
    config = LogConfig(name="State", period_in_ms=20)
    names = [f"stateEstimate.{axis}" for axis in ("x", "y", "z", "vx", "vy", "vz", "qw", "qx", "qy", "qz")]
    names.append("pm.vbat")
    for name in names:
        config.add_variable(name, "FP16")
    writer = csv.writer(sys.stdout)
    with SyncCrazyflie(args.uri, cf=Crazyflie()) as link:
        link.wait_for_params()
        for name in ("deck.bcLoco", "deck.bcAI", "stabilizer.estimator", "stabilizer.controller"):
            try:
                value = link.cf.param.get_value(name)
            except KeyError:
                value = "unavailable"
            print(f"{name}={value}", file=sys.stderr)
        writer.writerow(["host_monotonic_s", "firmware_ms", *names])
        samples = queue.Queue()

        def on_data(timestamp, data, _):
            samples.put((time.monotonic(), timestamp, data))

        link.cf.log.add_config(config)
        config.data_received_cb.add_callback(on_data)
        config.start()
        try:
            deadline = time.monotonic() + args.seconds
            count = 0
            while (remaining := deadline - time.monotonic()) > 0:
                try:
                    arrival, timestamp, data = samples.get(timeout=remaining)
                except queue.Empty:
                    break
                writer.writerow([arrival, timestamp, *(data[name] for name in names)])
                count += 1
            if count == 0:
                raise RuntimeError("No state samples received")
        finally:
            config.stop()



if __name__ == "__main__":
    main()
