#!/usr/bin/env python3
"""CPU の温度・周波数・熱による速度制限 (throttle) の回数を一定間隔で TSV に記録する (Linux, 試験用)。

  thermal_log.py [--interval 10] [--seconds 0 (= 止めるまで)]
列: 時刻, パッケージ温度, コア温度の最大, P コアの平均 MHz, E コアの平均 MHz, 区間の package/core throttle の増分 (ms)。
P/E は lscpu の最大周波数で分ける (14700KF: P 5.5GHz 台, E 4.3GHz)。
"""
import argparse
import glob
import time


def rd(p):
    with open(p) as f:
        return f.read().strip()


def hwmon_coretemp():
    for d in glob.glob("/sys/class/hwmon/hwmon*"):
        if rd(f"{d}/name") == "coretemp":
            return d
    raise SystemExit("coretemp が見つからない")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--interval", type=float, default=10)
    ap.add_argument("--seconds", type=float, default=0)
    a = ap.parse_args()
    hw = hwmon_coretemp()
    temps = {rd(p.replace("_input", "_label")): p for p in glob.glob(f"{hw}/temp*_input")}
    cpus = sorted(int(p.split("cpu")[-1]) for p in glob.glob("/sys/devices/system/cpu/cpu[0-9]*"))
    maxf = {c: int(rd(f"/sys/devices/system/cpu/cpu{c}/cpufreq/cpuinfo_max_freq")) for c in cpus}
    mid = (max(maxf.values()) + min(maxf.values())) / 2
    pc = [c for c in cpus if maxf[c] > mid]
    ec = [c for c in cpus if c not in pc]

    def thr():
        pk = int(rd("/sys/devices/system/cpu/cpu0/thermal_throttle/package_throttle_total_time_ms"))
        co = sum(int(rd(f"/sys/devices/system/cpu/cpu{c}/thermal_throttle/core_throttle_total_time_ms")) for c in cpus)
        return pk, co

    print("time\tpkg_C\tcore_max_C\tP_MHz\tE_MHz\tthr_pkg_ms\tthr_core_ms", flush=True)
    t0 = time.time()
    last = thr()
    while True:
        time.sleep(a.interval)
        pk = int(rd(temps["Package id 0"])) / 1000
        cm = max(int(rd(p)) for k, p in temps.items() if k.startswith("Core")) / 1000
        f = {c: int(rd(f"/sys/devices/system/cpu/cpu{c}/cpufreq/scaling_cur_freq")) / 1000 for c in cpus}
        now = thr()
        print(f"{time.strftime('%H:%M:%S')}\t{pk:.0f}\t{cm:.0f}\t{sum(f[c] for c in pc) / len(pc):.0f}\t"
              f"{sum(f[c] for c in ec) / max(1, len(ec)):.0f}\t{now[0] - last[0]}\t{now[1] - last[1]}", flush=True)
        last = now
        if a.seconds and time.time() - t0 >= a.seconds:
            break


if __name__ == "__main__":
    main()
