"""Watch the two DeHate seed groups of one M2 budget using the lab Slurm controller."""
import argparse
import datetime
import fcntl
import os
from pathlib import Path
import subprocess
import time

FINAL = {"COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY",
         "NODE_FAIL", "BOOT_FAIL", "DEADLINE", "REVOKED", "PREEMPTED"}


def run(*cmd):
    return subprocess.check_output(cmd, text=True, timeout=40).strip()


def probe(job, name, host, tag, folder):
    records = run("sacct", "-j", job, "-n", "-P", "-o",
                  "JobIDRaw,JobName%60,State%40,ExitCode,Submit,NodeList,User,WorkDir")
    rows = [line.split("|") for line in records.splitlines()]
    main = next(row for row in rows if row[0] == job)
    identity = (main[1], main[4], main[6], main[7])
    stamp = folder / (job + ".identity")
    if main[1] != name or main[6] != os.environ["USER"] or main[7] != str(Path.cwd()):
        raise ValueError(main)
    if not stamp.exists():
        stamp.write_text(str(identity))
    if stamp.read_text() != str(identity):
        raise ValueError("Job identity changed")
    state = main[2].split()[0]
    if state not in FINAL:
        return state, False
    # Wait through epilog and all child steps, including background training and replay.
    if any(row[2].split()[0] not in FINAL for row in rows):
        return "DRAINING", False
    if job in run("squeue", "-h", "-u", main[6], "-o", "%A").splitlines():
        return "IN_QUEUE", False
    if main[5] not in ("None assigned", ""):
        processes = run("ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
                        host, 'hostname; ps -u "$USER" -o args=').splitlines()
        if processes[0] != main[5]:
            raise ValueError("Check job host: " + main[5])
        if any("/m2/" in line and tag in line and "dehate" in line
               and ("python" in line or "sbatch_search.sh" in line)
               for line in processes[1:]):
            return "WORKERS_PRESENT", False
    return state + "/" + main[3], True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("tag", choices=["tc8", "tc24"])
    parser.add_argument("host", choices=["uoa-lab1", "uoa-lab3"])
    parser.add_argument("thread")
    parser.add_argument("jobs", nargs=2, type=int)
    parser.add_argument("--host-b", choices=["uoa-lab1", "uoa-lab3"])
    args = parser.parse_args()
    hosts = [args.host, args.host_b or args.host]
    root = Path("runs/20261212_halt_revision/m2") / args.tag
    out = root / "monitor" / ("dehate_" + "_".join(map(str, args.jobs)))
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / "monitor.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    (out / "monitor.pid").write_text(str(os.getpid()))
    sent = out / "notification_sent"
    while not sent.exists():
        now = datetime.datetime.now().astimezone().isoformat()
        try:
            states = {j: probe(str(j), f"m2_{args.tag}_dehate_{suffix}", host,
                               args.tag, out) for j, suffix, host in zip(args.jobs, "ab", hosts)}
            print(now, states, flush=True)
            if all(done for state, done in states.values()):
                result = "调度结束" if all(s == "COMPLETED/0:0" for s, _ in states.values()) else "异常结束"
                msg = (f"M2 DeHate {args.tag} {dict(zip(args.jobs, hosts))} {root} {now} {result} {states}。"
                       "回传并核验三 seed 的训练及 replay 输出，检查实际 trial 数和六档预算完整性，"
                       "按 K=8 验证 AP 选配置，更新 D.5 对照、STATUS 和清单并汇报。勿仅凭退出码认定完成。")
                print(run(str(Path.home()/".local/bin/codex"), "queue", "--thread",
                          args.thread, "--message", msg), flush=True)
                sent.write_text(msg)
                return
        except (OSError, subprocess.SubprocessError, ValueError, StopIteration, IndexError) as exc:
            print(now, "retry", repr(exc), flush=True)
        time.sleep(120)


if __name__ == "__main__":
    main()
