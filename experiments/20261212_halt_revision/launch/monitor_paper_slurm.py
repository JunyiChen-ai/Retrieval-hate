"""Local read-only Slurm watcher. Launch from the repository root with JOB THREAD."""
from datetime import datetime
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

W7 = 'reviewer_additions/c_state_slope'
E2 = 'e2_halt_qwen3'
JOBS = {
    '2772': ('c_slope_hcs_hmm', W7, 'W7 HateMM，核验三个 seed 的训练和 replay'),
    '2773': ('c_slope_dh_a', W7, 'W7 DeHate A，核验该组训练和 replay，检查 2774'),
    '2774': ('c_slope_dh_b', W7, 'W7 DeHate B，核验该组训练和 replay，检查 2773'),
    '2791': ('m2_tc24_hatemm', 'm2/tc24', 'D.5 HateMM cap 24，核验三 seed、各预算 replay 和相对变化'),
    '2797': ('e2q3_extract_dh', E2+'/extract', '核验 DeHate Qwen3 缓存覆盖和节点数，检查依赖作业 2798'),
    '2798': ('e2q3_search_dh', E2, '核验 DeHate Qwen3 搜索与 replay 的各 seed 及预算'),
}
FINAL = set('COMPLETED FAILED CANCELLED TIMEOUT OUT_OF_MEMORY NODE_FAIL BOOT_FAIL DEADLINE REVOKED PREEMPTED SPECIAL_EXIT'.split())


def run(*cmd):
    return subprocess.check_output(cmd, text=True, timeout=45).strip()


def probe(job, name, host, node, root, out):
    raw = run('sacct', '-nP', '-j', job, '-o',
              'JobIDRaw,JobName%60,State%40,ExitCode,Submit,NodeList,User,WorkDir,StdOut')
    rows = [line.split('|') for line in raw.splitlines()]
    main = next(r for r in rows if r[0] == job)
    if (main[1] != name or main[6] != os.environ['USER'] or main[7] != str(Path.cwd())
            or Path(main[8]).parent != root.resolve() or main[5] not in ('', 'None assigned', node)):
        raise ValueError(main)
    stamp = out / 'identity'
    identity = '|'.join(main[i] for i in (0, 1, 4, 6, 7, 8))
    if not stamp.exists():
        stamp.write_text(identity)
    if stamp.read_text() != identity:
        raise ValueError('Slurm job identity changed')
    state = main[2].split()[0]
    if state not in FINAL:
        return state, False
    if any(r[2].split()[0] not in FINAL for r in rows):
        return 'DRAINING', False
    if job in run('squeue', '-hu', main[6], '-o', '%A').splitlines():
        return 'IN_QUEUE', False
    if main[5] == node:
        # Slurm cgroups include all descendants, even if their program names change.
        check = ('hostname && cd /sys/fs/cgroup/system.slice/slurmstepd.scope && '
                 f'if test -d job_{job}; then cat job_{job}/cgroup.events; else echo gone; fi')
        if node == os.uname().nodename.split('.')[0]:
            info = run('bash', '-c', check)
        else:
            info = run('ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', host, check)
        lines = info.splitlines()
        if lines[0] != node:
            raise ValueError(info)
        if 'gone' not in lines and 'populated 0' not in lines:
            return 'WORKERS_PRESENT', False
    return state + '/' + main[3], True


def main(job, thread, target=None):
    name, path, todo = JOBS[job]
    host, node = ('uoa-lab3', 'sc474398') if path.startswith(E2) else ('uoa-lab1', 'sc474397')
    if target == 'uoa-lab2':
        host, node = target, 'sc474399'
    root = Path('runs/20261212_halt_revision') / path
    out = root / 'monitor' / job
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / 'monitor.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    (out / 'monitor.pid').write_text(str(os.getpid()))
    sent = out / 'notification_sent'
    while not sent.exists():
        now = datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')
        try:
            state, done = probe(job, name, host, node, root, out)
            print(now, job, name, host, state, flush=True)
            if done:
                result = '调度结束' if state == 'COMPLETED/0:0' else '异常结束'
                msg = (f'实验监控通知 {now} {host} {job} {name} {root} {result} {state}。'
                       f'请核实进程及原始输出，回传结果，{todo}，更新 STATUS 并汇报。退出码不能代替完整性检查。')
                print(run(str(Path.home()/'.local/bin/codex'), 'queue', '--thread', thread,
                          '--message', msg), flush=True)
                sent.write_text(msg)
                return
        except (OSError, subprocess.SubprocessError, ValueError, StopIteration, IndexError) as exc:
            print(now, 'retry', repr(exc), flush=True)
        time.sleep(120)


if __name__ == '__main__':
    main(*sys.argv[1:])
